"""Manual runtime controls (mesh/runtime/runtime_controls.py): document
validation, sequence monotonicity, expiry, the rank-0 -> box broadcast,
the syncer's outer-momentum diagnostic override (exact tensors, the guards
it must never defeat, record pins + replay, reset idempotency), the
checkpoint request through the save schedule, the governor hold / accum
overrides and the log control."""
from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.runtime import runtime_controls as rc_mod
from mesh.runtime.runtime_controls import (
    CheckpointControl,
    ControlsError,
    GovernorControl,
    LogControl,
    OuterMomentumControl,
    RuntimeControls,
    parse_controls_document,
    parse_controls_text,
    plan_checkpoint_entries,
    render_controls,
    sync_across_ranks,
)
from mesh.runtime.runtime_controls_trainer import (
    TrainerControls,
    apply_accum_controls,
    checkpoint_request_verdict,
    fleet_min_step,
    governor_verdict,
    schedule_checkpoint_request,
)
from mesh.runtime.save_schedule import SaveSchedule, ScheduleEntry, parse_schedule_text
from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, MergeResult, SyncerConfig
from mesh.runtime.trunk_syncer.outer import ControllerState, outer_step

ISSUED = "2026-09-07T12:00:00Z"
ISSUED_EPOCH = 1788782400.0  # 2026-09-07T12:00:00Z


def _doc(sequence=1, entries=None, **kw):
    doc = {"schema": 1, "sequence": sequence, "issued_at": ISSUED, "note": "test", "entries": entries or {}}
    doc.update(kw)
    return doc


def _write(path: Path, doc) -> None:
    path.write_text(json.dumps(doc) if not isinstance(doc, str) else doc)


class _Log(list):
    def __call__(self, line: str) -> None:
        self.append(line)


# --------------------------------------------------------------------------
# document validation
# --------------------------------------------------------------------------


def test_parse_valid_document_every_entry():
    doc = parse_controls_document(_doc(7, {
        "outer_momentum": {"mu": 0.5, "floor": 0.1, "force_apply": True, "reset": False, "ttl_s": 60},
        "outer_momentum_avg": {"mu": None, "force_apply": False},
        "checkpoint": {"request_step": 4608, "expires_step": 4608},
        "governor": {"hold_ahead_steps": 64, "accum_target_multiplier": 0.8, "accum_freeze": 12, "pause": False},
        "log": {"log_every": 1, "extra_keys": ["trunk/settled_through"]},
    }))
    assert doc.sequence == 7 and doc.issued_at_epoch == ISSUED_EPOCH
    assert isinstance(doc.entries["outer_momentum"], OuterMomentumControl)
    assert doc.entries["outer_momentum"].mu == 0.5 and doc.entries["outer_momentum"].force_apply
    assert isinstance(doc.entries["checkpoint"], CheckpointControl) and doc.entries["checkpoint"].request_step == 4608
    assert isinstance(doc.entries["governor"], GovernorControl) and doc.entries["governor"].accum_freeze == 12
    assert isinstance(doc.entries["log"], LogControl) and doc.entries["log"].extra_keys == ("trunk/settled_through",)
    text = render_controls(doc)
    assert parse_controls_text(text).to_dict() == doc.to_dict()


@pytest.mark.parametrize("bad", [
    {"schema": 2, "sequence": 1, "entries": {}},
    {"schema": 1, "sequence": 0, "entries": {}},
    {"schema": 1, "sequence": True, "entries": {}},
    {"schema": 1, "sequence": 1, "entries": []},
    {"schema": 1, "sequence": 1, "entries": {}, "bogus": 1},
    {"schema": 1, "sequence": 1, "entries": {"nope": {}}},
    {"schema": 1, "sequence": 1, "entries": {"outer_momentum": {"mu": "0.5"}}},
    {"schema": 1, "sequence": 1, "entries": {"outer_momentum": {"mu": 1.5}}},
    {"schema": 1, "sequence": 1, "entries": {"outer_momentum": {"floor": -0.1}}},
    {"schema": 1, "sequence": 1, "entries": {"outer_momentum": {"force_apply": 1}}},
    {"schema": 1, "sequence": 1, "entries": {"outer_momentum": {"unknown": 1}}},
    {"schema": 1, "sequence": 1, "entries": {"checkpoint": {"request_step": 4600}}},
    {"schema": 1, "sequence": 1, "entries": {"checkpoint": {}}},
    {"schema": 1, "sequence": 1, "entries": {"governor": {"hold_ahead_steps": 0}}},
    {"schema": 1, "sequence": 1, "entries": {"governor": {"accum_target_multiplier": 0.0}}},
    {"schema": 1, "sequence": 1, "entries": {"governor": {"pause": "yes"}}},
    {"schema": 1, "sequence": 1, "entries": {"log": {"extra_keys": "a,b"}}},
    {"schema": 1, "sequence": 1, "entries": {"log": {"log_every": -1}}},
    {"schema": 1, "sequence": 1, "entries": {"log": {"ttl_s": 10}}},          # ttl without issued_at
    {"schema": 1, "sequence": 1, "issued_at": "yesterday", "entries": {}},
    {"schema": 1, "sequence": 1, "entries": {"outer_momentum": {"ttl_s": 0}}, "issued_at": ISSUED},
])
def test_parse_rejects_invalid_documents(bad):
    with pytest.raises(ControlsError):
        parse_controls_document(bad)


def test_parse_text_caps_size_and_depth():
    with pytest.raises(ControlsError):
        parse_controls_text(b" " * (rc_mod.MAX_FILE_BYTES + 1))
    nested = '{"schema":1,"sequence":1,"entries":{"log":{"extra_keys":' + "[" * 10 + "]" * 10 + "}}}"
    with pytest.raises(ControlsError):
        parse_controls_text(nested)
    with pytest.raises(ControlsError):
        parse_controls_text(b"{not json")


def test_parse_clip_document_does_not_import_torch():
    """A controls document with a clip entry parses in a process that cannot import torch."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "class _BlockTorch:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
        "            raise ImportError('torch blocked')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockTorch())\n"
        "from mesh.runtime.runtime_controls import parse_controls_document\n"
        "doc = {\n"
        "    'schema': 1,\n"
        "    'sequence': 1,\n"
        "    'issued_at': '2026-09-07T12:00:00Z',\n"
        "    'note': 'torch-free',\n"
        "    'entries': {'clip': {'tied_head': {'mode': 'abs', 'value': 0.5}}},\n"
        "}\n"
        "parsed = parse_controls_document(doc)\n"
        "got = parsed.entries['clip'].tied_head\n"
        "if got != {'mode': 'abs', 'value': 0.5}:\n"
        "    raise SystemExit('clip parse mismatch: ' + repr(got))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_expiry_by_step_and_ttl():
    doc = parse_controls_document(_doc(1, {
        "governor": {"pause": True, "expires_step": 100},
        "log": {"log_every": 1, "ttl_s": 30},
        "checkpoint": {"request_step": 4608},
    }))
    assert set(doc.active_entries(step=100, now=ISSUED_EPOCH + 30)) == {"governor", "log", "checkpoint"}
    assert set(doc.active_entries(step=101, now=ISSUED_EPOCH + 31)) == {"checkpoint"}
    # step-less evaluation (syncer) ignores expires_step; ttl still applies
    assert set(doc.active_entries(step=None, now=ISSUED_EPOCH + 31)) == {"governor", "checkpoint"}


# --------------------------------------------------------------------------
# polling: monotonic sequence, invalid, cleared, inert
# --------------------------------------------------------------------------


def test_poll_accepts_monotonic_rejects_stale_and_invalid_and_clears(tmp_path):
    file = tmp_path / "runtime_controls.json"
    lines = _Log()
    rc = RuntimeControls(file, rank=0, log=lines, poll_every=1, clock=lambda: ISSUED_EPOCH + 1)
    assert rc.enabled and rc.poll(1) is False and rc.active(1) == {}          # inert: no file
    _write(file, _doc(3, {"log": {"log_every": 1}}))
    assert rc.poll(2) is True and rc.sequence == 3 and rc.version == 1
    assert set(rc.active(2)) == {"log"}
    assert rc.note_applied(2) and lines[-1].startswith("runtime_controls_applied=")
    payload = json.loads(lines[-1].split("=", 1)[1])
    assert payload["sequence"] == 3 and payload["step"] == 2 and "log" in payload["active"]
    assert rc.note_applied(3) is False                                          # unchanged: no repeat line
    # a stale (lower) sequence is ignored with one line, the held document stays
    _write(file, _doc(2, {"governor": {"pause": True}}))
    os.utime(file, ns=(1, 1))
    assert rc.poll(3) is False and rc.sequence == 3 and set(rc.active(3)) == {"log"}
    assert any("runtime_controls_REJECTED" in line and "non_monotonic_sequence" in line for line in lines)
    assert rc.poll(4) is False and sum("REJECTED" in line for line in lines) == 1    # same signature: no re-log
    # equal sequence is also stale
    _write(file, _doc(3, {"governor": {"pause": True}}))
    os.utime(file, ns=(2, 2))
    assert rc.poll(5) is False and set(rc.active(5)) == {"log"}
    # invalid document: ignored as a whole, one line
    _write(file, '{"schema": 1, "sequence": 9, "entries": {"log": {"log_every": "x"}}}')
    os.utime(file, ns=(3, 3))
    assert rc.poll(6) is False and set(rc.active(6)) == {"log"} and rc.sequence == 3
    assert sum("runtime_controls_INVALID" in line for line in lines) == 1
    assert rc.poll(7) is False and sum("runtime_controls_INVALID" in line for line in lines) == 1
    # newer sequence accepted
    _write(file, _doc(4, {"governor": {"pause": True}}))
    os.utime(file, ns=(4, 4))
    assert rc.poll(8) is True and rc.sequence == 4 and set(rc.active(8)) == {"governor"} and rc.version == 2
    # removing the file clears everything; the sequence floor stays
    file.unlink()
    assert rc.poll(9) is True and rc.active(9) == {} and rc.sequence == 4 and rc.version == 3
    assert any("runtime_controls_file_cleared" in line for line in lines)
    _write(file, _doc(4, {"governor": {"pause": True}}))
    assert rc.poll(10) is False and rc.active(10) == {}                          # floor still enforced
    metrics = rc.step_metrics(10)
    assert metrics["runtime_controls.sequence"] == 4.0 and metrics["runtime_controls.active_entries"] == 0.0


def test_poll_cadence_and_safe_poll_never_raises(tmp_path, monkeypatch):
    file = tmp_path / "runtime_controls.json"
    _write(file, _doc(1, {"log": {"log_every": 2}}))
    lines = _Log()
    rc = RuntimeControls(file, rank=0, log=lines, poll_every=4)
    assert rc.poll(1) is True          # first poll always
    _write(file, _doc(2, {"log": {"log_every": 3}}))
    os.utime(file, ns=(5, 5))
    assert rc.poll(2) is False and rc.poll(3) is False and rc.sequence == 1   # not a poll step
    assert rc.poll(4) is True and rc.sequence == 2
    assert rc.poll(4) is False                                                  # never twice per step
    monkeypatch.setattr(rc_mod, "parse_controls_text", lambda t: (_ for _ in ()).throw(RuntimeError("boom")))
    _write(file, _doc(3, {"log": {"log_every": 4}}))
    os.utime(file, ns=(6, 6))
    assert rc.safe_poll(8) is False and rc.sequence == 2
    assert any("runtime_controls_poll_FAILED" in line for line in lines)


def test_disabled_without_directory(monkeypatch):
    monkeypatch.delenv(rc_mod.ENV_FILE, raising=False)
    rc = RuntimeControls.from_env(None)
    assert not rc.enabled and rc.poll(1) is False and rc.active(1) == {}
    assert sync_across_ranks(rc, 1, rank=0, world_size=8, broadcast=True) is False


# --------------------------------------------------------------------------
# rank-0 -> box broadcast (real gloo, 2 ranks)
# --------------------------------------------------------------------------


def _gloo_worker(rank, world_size, init_file, tmp, result_dir):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=120))
    try:
        file = Path(tmp) / ("runtime_controls.json" if rank == 0 else f"absent_r{rank}.json")
        lines = []
        rc = RuntimeControls(file, rank=rank, log=lines.append, poll_every=1, clock=lambda: ISSUED_EPOCH)
        trace = []
        for step in range(1, 13):
            if rank == 0 and step == 3:
                _write(file, _doc(1, {"log": {"log_every": 1}}))
            if rank == 0 and step == 6:
                _write(file, _doc(2, {"governor": {"pause": False, "hold_ahead_steps": 64}, "log": {"log_every": 2}}))
                os.utime(file, ns=(10 ** 9, 10 ** 9))
            if rank == 0 and step == 8:
                _write(file, '{"schema": 1, "sequence": 5, "entries": {"log": {"log_every": "x"}}}')
                os.utime(file, ns=(2 * 10 ** 9, 2 * 10 ** 9))
            if rank == 0 and step == 10:
                file.unlink()
            changed = sync_across_ranks(rc, step, rank=rank, world_size=world_size,
                                        device=torch.device("cpu"), group=None, broadcast=True)
            trace.append([step, int(changed), rc.version, rc.sequence, rc.digest, sorted(rc.active(step))])
        Path(result_dir, f"r{rank}.json").write_text(json.dumps({"trace": trace, "lines": lines,
                                                                 "file_exists": file.exists()}))
    finally:
        dist.destroy_process_group()


def test_gloo_rank0_reads_and_every_rank_installs_identical_documents(tmp_path):
    import multiprocessing

    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("gloo unavailable")
    if "spawn" not in multiprocessing.get_all_start_methods():
        pytest.skip("spawn unavailable")
    import torch.multiprocessing as mp

    result_dir = tmp_path / "results"
    result_dir.mkdir()
    mp.spawn(_gloo_worker, args=(2, str(tmp_path / "gloo-init"), str(tmp_path), str(result_dir)), nprocs=2, join=True)
    r0, r1 = (json.loads((result_dir / f"r{r}.json").read_text()) for r in range(2))
    assert [row[2:] for row in r0["trace"]] == [row[2:] for row in r1["trace"]], "rank 1 disagrees with rank 0"
    by_step = {row[0]: row for row in r0["trace"]}
    assert by_step[3][1] == 1 and by_step[3][3] == 1 and by_step[3][5] == ["log"]
    assert by_step[6][3] == 2 and by_step[6][5] == ["governor", "log"]
    assert by_step[8][3] == 2 and by_step[9][3] == 2                      # invalid file ignored on both ranks
    assert by_step[10][5] == [] and by_step[10][4] == "" and by_step[12][3] == 2   # cleared, floor kept
    done = [line for line in r0["lines"] if line.startswith("runtime_controls_broadcast_done")]
    assert len(done) == 3 and all(line.endswith("acked=2/2") for line in done)
    assert not r1["file_exists"]
    installed = [line for line in r1["lines"] if line.startswith("runtime_controls_installed")]
    assert len(installed) == 3 and "cleared=1" in installed[-1]


# --------------------------------------------------------------------------
# the syncer's outer-momentum override: exact tensors
# --------------------------------------------------------------------------


def _cfg(mode="control", **kw) -> SyncerConfig:
    kw.setdefault("density_schedule", "0:0.25")
    return SyncerConfig(memory_mode=mode, block_size=128, **kw)


def _merge(F, Dd=None, *, cancelled=False, rho=0.5):
    Dd = torch.zeros_like(F) if Dd is None else Dd
    return MergeResult(
        cls=CLS_RDA, F=F, Dd=Dd, Qbar=F.clone(), cons=0.0 if cancelled else 1.0, N=float(F.norm()), amp=1.0,
        mass=1.0, rho=rho, n_admitted=4, n_nonzero=4, n_rda=4, density=0.25, version=1,
        is_zero=bool(F.norm() == 0), cancelled=cancelled, support=(F != 0) | (Dd != 0),
    )


def _F(seed=1, n=1000):
    return torch.randn(n, generator=torch.Generator().manual_seed(seed))


def test_no_controls_is_bit_identical_and_records_no_rc_keys():
    F = _F()
    u0 = F * 0.5
    base = outer_step(u0, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_RDA)
    same = outer_step(u0, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_RDA, controls=None)
    assert torch.equal(base.M, same.M) and torch.equal(base.u_new, same.u_new) and torch.equal(base.D, same.D)
    assert base.stats == same.stats and not any(k.startswith("rc_") for k in base.stats)
    # an entry object with nothing set is also identical in the math (only telemetry keys are added)
    inert = outer_step(u0, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_RDA, controls=OuterMomentumControl())
    assert torch.equal(base.M, inert.M) and torch.equal(base.u_new, inert.u_new) and torch.equal(base.D, inert.D)
    assert inert.stats["rc_active"] == 1.0 and inert.stats["rc_mu"] == -1.0


def test_mu_override_replaces_the_ceiling_and_the_cap_still_binds():
    F = _F()
    u0 = F * 0.5                                   # aligned: gate 1; boundary 1: mu_max 0.2, cap 0.25||F||
    base = outer_step(u0, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_RDA)
    torch.testing.assert_close(base.u_new, 1.1 * F)
    torch.testing.assert_close(base.M, 0.22 * F)
    step = outer_step(u0, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_RDA,
                      controls=OuterMomentumControl(mu=0.5))
    assert step.stats["mu_max"] == 0.5 and step.stats["mu_eff"] == pytest.approx(0.5)
    # u' = 0.5 u + F = 1.25 F, M = 0.625 F capped at 0.25 ||F|| -> scale 0.4: M = 0.25 F, u' = 0.5 F (no windup)
    assert step.stats["momentum_scale"] == pytest.approx(0.4, rel=1e-5)
    torch.testing.assert_close(step.M, 0.25 * F, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(step.u_new, 0.5 * F, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(step.D, step.D_exact + 0.7 * step.M)         # settlement identity
    assert step.stats["rc_mu"] == 0.5 and step.stats["rc_active"] == 1.0
    # ef_only pins mu_max = 0; the operator ceiling wins explicitly
    ef = outer_step(u0, _merge(F), _cfg("ef_only"), ControllerState(), version=1, cls=CLS_RDA,
                    controls=OuterMomentumControl(mu=0.3))
    assert ef.stats["mu_max"] == 0.3 and ef.stats["M_norm"] > 0.0


def test_floor_raises_the_exposed_momentum_only():
    F = _F(2)
    u0 = F * 0.5
    step = outer_step(u0, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_RDA,
                      controls=OuterMomentumControl(floor=0.5))
    # base M = 0.22 F -> floored to 0.5 ||F||; the stored u is untouched (1.1 F)
    torch.testing.assert_close(step.M, 0.5 * F, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(step.u_new, 1.1 * F, rtol=1e-5, atol=1e-6)
    assert step.stats["rc_floor_scale"] == pytest.approx(0.5 / 0.22, rel=1e-5)
    torch.testing.assert_close(step.D, step.D_exact + 0.7 * step.M)
    # a floor below the applied momentum changes nothing
    low = outer_step(u0, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_RDA,
                     controls=OuterMomentumControl(floor=0.1))
    torch.testing.assert_close(low.M, 0.22 * F, rtol=1e-5, atol=1e-6)
    assert low.stats["rc_floor_scale"] == 1.0
    # zero momentum (u = 0 in control: gate 0) cannot be floored into existence
    zero = outer_step(torch.zeros_like(F), _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_RDA,
                      controls=OuterMomentumControl(floor=0.5))
    assert zero.stats["M_norm"] == 0.0 and zero.stats["rc_floor_scale"] == 1.0


def test_force_apply_bypasses_the_alignment_gate_and_exposes_momentum_on_a_cancelled_round():
    F = _F(3)
    u_bad = -0.5 * F                                # cos = -1: gate 0, negative decay keeps 0.25 u
    base = outer_step(u_bad, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_RDA)
    assert base.stats["gate"] == 0.0 and base.stats["M_norm"] == 0.0
    torch.testing.assert_close(base.u_new, F)
    forced = outer_step(u_bad, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_RDA,
                        controls=OuterMomentumControl(force_apply=True))
    assert forced.stats["gate"] == 1.0 and forced.stats["mu_eff"] == pytest.approx(0.2)
    # u' = 0.2 * (0.25 * -0.5 F) + F = 0.975 F ; M = 0.2 u' = 0.195 F (< cap 0.25)
    torch.testing.assert_close(forced.u_new, 0.975 * F, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(forced.M, 0.195 * F, rtol=1e-5, atol=1e-6)
    # cancelled round: F = 0. Control: u decays to 0, M = 0. Forced: M = mu_eff * u capped at ref x ratio
    u = F / float(F.norm()) * 10.0                  # ||u|| = 10
    zero = torch.zeros_like(F)
    ctl = ControllerState()
    ctl.cls_state(CLS_RDA).f_norm_ema = 2.0         # the reference for "relative to the update"
    plain = outer_step(u, _merge(zero, cancelled=True), _cfg(), ctl, version=1, cls=CLS_RDA)
    assert plain.stats["M_norm"] == 0.0 and float(plain.u_new.norm()) == 0.0 and plain.stats["cancelled"] == 1.0
    forced0 = outer_step(u, _merge(zero, cancelled=True), _cfg(), ctl, version=1, cls=CLS_RDA,
                         controls=OuterMomentumControl(force_apply=True))
    torch.testing.assert_close(forced0.u_new, 0.2 * u)
    # ||M|| = 0.2 * 10 = 2.0 > cap 2.0 * 0.25 = 0.5 -> capped: M = 0.05 u
    torch.testing.assert_close(forced0.M, 0.05 * u, rtol=1e-5, atol=1e-6)
    assert forced0.stats["rc_forced_zero"] == 1.0 and forced0.stats["cap_mom"] == pytest.approx(0.5)
    assert forced0.stats["momentum_scale"] == pytest.approx(0.25, rel=1e-5)
    torch.testing.assert_close(forced0.D_exact, zero)                           # nothing but momentum
    torch.testing.assert_close(forced0.D, 0.7 * forced0.M)
    # the reference cap binds harder: ||u|| = 100 -> ||M|| would be 20 -> capped at 0.5
    big = outer_step(u * 10.0, _merge(zero, cancelled=True), _cfg(), ctl, version=1, cls=CLS_RDA,
                     controls=OuterMomentumControl(force_apply=True))
    assert big.stats["M_norm"] == pytest.approx(0.5, rel=1e-5)
    # debt offered on a cancelled round: Dd' = 0 and s_debt = 0 (full re-credit) with or without force
    dd = torch.full_like(F, 0.01)
    forced_dd = outer_step(u, _merge(zero, dd, cancelled=True), _cfg(), ctl, version=1, cls=CLS_RDA,
                           controls=OuterMomentumControl(force_apply=True))
    assert forced_dd.s_debt == 0.0 and float(forced_dd.Dd_applied.norm()) == 0.0
    # nothing to expose (u = 0): a forced cancelled round is still an exact zero
    nothing = outer_step(zero, _merge(zero, cancelled=True), _cfg(), ctl, version=1, cls=CLS_RDA,
                         controls=OuterMomentumControl(force_apply=True))
    assert nothing.stats["M_norm"] == 0.0 and float(nothing.D.norm()) == 0.0 and nothing.stats["rc_forced_zero"] == 0.0


@pytest.mark.parametrize("mode", ["control", "candidate", "ef_only", "dd_plain"])
@pytest.mark.parametrize("cls", [CLS_RDA, CLS_AVG])
@pytest.mark.parametrize("mu", [None, 0.9])
def test_force_apply_cancelled_round_exposes_exactly_mu_eff_u(mode, cls, mu):
    """Cancelled round (||F|| = 0) under force_apply with the cap NOT binding:
    the exposed momentum is the decayed velocity M = u' = mu_eff u (the
    documented contract), never mu_eff^2 u; D = eta M; u' = mu_eff u."""
    F = _F(11)
    u = F / float(F.norm()) * 3.0                   # ||u|| = 3
    zero = torch.zeros_like(F)
    ctl = ControllerState()
    ctl.cls_state(cls).f_norm_ema = 1.0e6           # reference huge: the cap cannot bind
    step = outer_step(u, _merge(zero, cancelled=True), _cfg(mode), ctl, version=1, cls=cls,
                      controls=OuterMomentumControl(force_apply=True, mu=mu))
    mu_eff = step.stats["mu_eff"]
    sens = 0.5 if cls == CLS_AVG else 1.0
    if mode == "ef_only" and mu is None:
        # ef_only pins mu_max = 0: nothing to expose, an exact zero update
        assert mu_eff == 0.0 and step.stats["rc_forced_zero"] == 0.0 and float(step.D.norm()) == 0.0
        return
    if mode == "dd_plain":
        expect_mu = 0.9 if mu is None else mu            # fixed mu: no gate, no sensitive scale
    else:
        expect_mu = (0.2 if mu is None else mu) * sens   # boundary 1 ceiling (or the override), gate forced 1
    assert mu_eff == pytest.approx(expect_mu)
    assert step.stats["rc_forced_zero"] == 1.0 and step.stats["momentum_scale"] == 1.0
    torch.testing.assert_close(step.u_new, mu_eff * u, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(step.M, mu_eff * u, rtol=1e-6, atol=1e-7)
    assert step.stats["M_norm"] == pytest.approx(mu_eff * 3.0, rel=1e-5)
    torch.testing.assert_close(step.D_exact, zero)
    torch.testing.assert_close(step.D, 0.7 * step.M)
    # without the override the cancelled round exposes nothing and only decays u
    plain = outer_step(u, _merge(zero, cancelled=True), _cfg(mode), ctl, version=1, cls=cls)
    assert plain.stats["M_norm"] == 0.0
    torch.testing.assert_close(plain.u_new, plain.stats["mu_eff"] * u, rtol=1e-6, atol=1e-7)
    if mode == "dd_plain":
        # dd_plain zero branch: u decayed by the fixed mu 0.9 (no sensitive scale), M = 0
        assert plain.stats["mu_eff"] == pytest.approx(0.9)


def test_force_apply_cancelled_round_respects_the_arm_switch_cap():
    """First version after an arm switch: a forced cancelled round's exposure is
    capped at the previous applied ||M|| like every other branch (0 -> M = 0)."""
    F = _F(12)
    u = F / float(F.norm()) * 3.0
    zero = torch.zeros_like(F)
    ctl = ControllerState()
    cs = ctl.cls_state(CLS_RDA)
    cs.f_norm_ema = 1.0e6
    cs.versions, cs.mode, cs.m_norm_last = 5, "ef_only", 0.0      # previous arm exposed nothing
    step = outer_step(u, _merge(zero, cancelled=True), _cfg("candidate"), ctl, version=6, cls=CLS_RDA,
                      controls=OuterMomentumControl(force_apply=True, mu=0.9))
    assert step.stats["switched"] == 1.0 and step.stats["switch_cap"] == 0.0
    assert step.stats["M_norm"] == 0.0 and float(step.D.norm()) == 0.0
    torch.testing.assert_close(step.u_new, 0.9 * u, rtol=1e-6, atol=1e-7)   # the stored velocity still decays only
    cs.m_norm_last = 0.5                                             # previous arm exposed 0.5
    capped = outer_step(u, _merge(zero, cancelled=True), _cfg("candidate"), ctl, version=6, cls=CLS_RDA,
                        controls=OuterMomentumControl(force_apply=True, mu=0.9))
    assert capped.stats["M_norm"] == pytest.approx(0.5, rel=1e-5)
    torch.testing.assert_close(capped.D, 0.7 * capped.M)
    # the floor runs AFTER the switch cap (as in the F > 0 branch): it lifts the capped M to floor x ref ...
    cs.f_norm_ema = 2.0
    floored = outer_step(u, _merge(zero, cancelled=True), _cfg("candidate"), ctl, version=6, cls=CLS_RDA,
                         controls=OuterMomentumControl(force_apply=True, mu=0.9, floor=1.0))
    assert floored.stats["M_norm"] == pytest.approx(2.0, rel=1e-5)
    # ... but a switch cap of 0 leaves nothing to floor
    cs.m_norm_last = 0.0
    none = outer_step(u, _merge(zero, cancelled=True), _cfg("candidate"), ctl, version=6, cls=CLS_RDA,
                      controls=OuterMomentumControl(force_apply=True, mu=0.9, floor=1.0))
    assert none.stats["M_norm"] == 0.0 and none.stats["rc_floor_scale"] == 1.0


@pytest.mark.parametrize("mode", ["control", "candidate"])
def test_cap_mult_scales_the_momentum_cap_for_exposure_and_stored_velocity(mode):
    """Past the ramp (cap ratio 0.75, mu_max 0.7) with an aligned large velocity the cap binds at 0.75 ||F||;
    cap_mult 2 moves it to 1.5 ||F||; the stored u is capped by the same factor (no windup); D = eta (F + Dd' + M)."""
    F = _F(21)
    u0 = 5.0 * F                                               # cos = 1: gate 1
    cfg = _cfg(mode, ramp_boundaries=1)
    base = outer_step(u0, _merge(F), cfg, ControllerState(), version=1, cls=CLS_RDA)
    assert base.stats["cap_mom"] == pytest.approx(0.75 * float(F.norm()), rel=1e-5)
    assert base.stats["M_norm"] == pytest.approx(0.75 * float(F.norm()), rel=1e-4)
    # u' = 0.7 * 5F + F = 4.5 F ; M = 0.7 u' = 3.15 F -> scale 0.75 / 3.15 on M AND u'
    torch.testing.assert_close(base.u_new, 4.5 * F * (0.75 / 3.15), rtol=1e-4, atol=1e-5)
    for mult, expect in ((2.0, 1.5), (4.0, 3.0)):
        step = outer_step(u0, _merge(F), cfg, ControllerState(), version=1, cls=CLS_RDA,
                          controls=OuterMomentumControl(cap_mult=mult))
        assert step.stats["cap_mom"] == pytest.approx(expect * float(F.norm()), rel=1e-5)
        assert step.stats["M_norm"] == pytest.approx(expect * float(F.norm()), rel=1e-4)
        torch.testing.assert_close(step.M, expect * F, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(step.u_new, 4.5 * F * (expect / 3.15), rtol=1e-4, atol=1e-5)   # no windup
        torch.testing.assert_close(step.D, step.D_exact + 0.7 * step.M)                         # settlement
        torch.testing.assert_close(step.D_exact, 0.7 * (F + step.Dd_applied))
        assert step.stats["rc_cap_mult"] == mult and step.stats["mu_eff"] == base.stats["mu_eff"]
    # a cap that no longer binds exposes the uncapped M = 3.15 F (cap_mult 8 -> 6 ||F||)
    loose = outer_step(u0, _merge(F), cfg, ControllerState(), version=1, cls=CLS_RDA,
                       controls=OuterMomentumControl(cap_mult=8.0))
    assert loose.stats["momentum_scale"] == 1.0
    torch.testing.assert_close(loose.M, 3.15 * F, rtol=1e-4, atol=1e-5)
    # debt caps are NOT scaled: the offer cap stays at its ratio x ||F||
    dd = F.flip(0) * 0.3
    with_debt = outer_step(u0, _merge(F, dd), cfg, ControllerState(), version=1, cls=CLS_RDA,
                           controls=OuterMomentumControl(cap_mult=2.0))
    ref_debt = outer_step(u0, _merge(F, dd), cfg, ControllerState(), version=1, cls=CLS_RDA)
    assert with_debt.stats["cap_debt"] == pytest.approx(ref_debt.stats["cap_debt"])
    assert with_debt.stats["cap_stale"] == pytest.approx(ref_debt.stats["cap_stale"])
    torch.testing.assert_close(with_debt.D, with_debt.D_exact + 0.7 * with_debt.M)
    assert float(with_debt.Dd_applied.norm()) == pytest.approx(with_debt.s_debt * float(dd.norm()), rel=1e-4)


def test_cap_mult_on_the_avg_class_keeps_the_sensitive_scale_and_the_forced_cancelled_round():
    F = _F(22)
    u0 = 5.0 * F
    cfg = _cfg("control", ramp_boundaries=1)
    base = outer_step(u0, _merge(F), cfg, ControllerState(), version=1, cls=CLS_AVG)
    doubled = outer_step(u0, _merge(F), cfg, ControllerState(), version=1, cls=CLS_AVG,
                         controls=OuterMomentumControl(cap_mult=2.0))
    assert doubled.stats["cap_mom"] == pytest.approx(2.0 * base.stats["cap_mom"], rel=1e-6)
    assert doubled.stats["sens"] == base.stats["sens"] == 0.5
    # forced cancelled round: the reference cap (fresh-norm EMA x ratio) is scaled too
    u = F / float(F.norm()) * 10.0
    zero = torch.zeros_like(F)
    ctl = ControllerState()
    ctl.cls_state(CLS_RDA).f_norm_ema = 2.0
    capped = outer_step(u, _merge(zero, cancelled=True), cfg, ctl, version=1, cls=CLS_RDA,
                        controls=OuterMomentumControl(force_apply=True))
    wider = outer_step(u, _merge(zero, cancelled=True), cfg, ctl, version=1, cls=CLS_RDA,
                       controls=OuterMomentumControl(force_apply=True, cap_mult=2.0))
    assert capped.stats["cap_mom"] == pytest.approx(2.0 * 0.75)
    assert wider.stats["cap_mom"] == pytest.approx(2.0 * 0.75 * 2.0)
    assert capped.stats["M_norm"] == pytest.approx(1.5, rel=1e-5) and wider.stats["M_norm"] == pytest.approx(3.0, rel=1e-5)
    torch.testing.assert_close(wider.u_new, 0.7 * u)             # the stored velocity only decays (no windup)
    torch.testing.assert_close(wider.D, 0.7 * wider.M) and torch.testing.assert_close(wider.D_exact, zero)
    # cap_mult alone on a cancelled round exposes nothing (no force): u decays, M = 0
    alone = outer_step(u, _merge(zero, cancelled=True), cfg, ctl, version=1, cls=CLS_RDA,
                       controls=OuterMomentumControl(cap_mult=3.0))
    assert alone.stats["M_norm"] == 0.0


def test_cap_mult_parsing_bounds_and_pins_round_trip():
    from mesh.runtime.trunk_syncer.syncer import controls_from_record_stats, record_control_pins

    ok = rc_mod.parse_entry("outer_momentum", {"cap_mult": 2.0})
    assert ok.cap_mult == 2.0 and ok.overrides
    assert rc_mod.parse_entry("outer_momentum_avg", {"cap_mult": 8}).cap_mult == 8.0
    assert rc_mod.parse_entry("outer_momentum", {"cap_mult": None}).cap_mult is None
    assert not rc_mod.parse_entry("outer_momentum", {}).overrides
    for bad in (0, 0.0, -1.0, 8.01, "2", float("inf"), True):
        with pytest.raises(rc_mod.ControlsError):
            rc_mod.parse_entry("outer_momentum", {"cap_mult": bad})
    with pytest.raises(ValueError):
        outer_step(_F(), _merge(_F()), _cfg(), ControllerState(), version=1, cls=CLS_RDA,
                   controls=SimpleNamespace(cap_mult=0.0))
    delta: dict = {}
    record_control_pins(delta, {"rda": OuterMomentumControl(cap_mult=1.5, mu=0.9)}, 7, classes=("rda",))
    assert delta["rc.rda.cap_mult"] == 1.5 and delta["rc.sequence"] == 7.0
    back = controls_from_record_stats(delta)["rda"]
    assert back.cap_mult == 1.5 and back.mu == 0.9 and not back.force_apply
    plain: dict = {}
    record_control_pins(plain, {"rda": OuterMomentumControl(mu=0.9)}, 7, classes=("rda",))
    assert "rc.rda.cap_mult" not in plain and controls_from_record_stats(plain)["rda"].cap_mult is None


def test_syncer_applies_cap_mult_on_the_next_version_pins_logs_and_replays(tmp_path, caplog):
    from mesh.runtime.trunk_syncer.syncer import replay
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE

    caplog.set_level(logging.INFO)
    s, t, clock, cfg = _syncer(tmp_path)
    file = s.runtime_controls.controls_file
    assert _round(s, t, clock)[0].kind == KIND_UPDATE
    _write(file, _doc(1, {"outer_momentum": {"cap_mult": 2.0}, "outer_momentum_avg": {"cap_mult": 3.0}}))
    rec = _round(s, t, clock)[0]
    assert rec.kind == KIND_UPDATE
    assert rec.stats["rc.rda.cap_mult"] == 2.0 and rec.stats["rc.avg.cap_mult"] == 3.0
    assert rec.stats["rda.step.rc_cap_mult"] == 2.0
    overrides = [r.getMessage() for r in caplog.records if "runtime_controls_override=outer_momentum" in r.getMessage()]
    assert any("cls=rda" in m and "cap_mult=2.0" in m for m in overrides)
    assert any("cls=avg" in m and "cap_mult=3.0" in m for m in overrides)
    _write(file, _doc(2, {"outer_momentum": {"cap_mult": 1.5}}))
    os.utime(file, ns=(10 ** 9, 10 ** 9))
    rec2 = _round(s, t, clock)[0]
    assert rec2.stats["rc.rda.cap_mult"] == 1.5 and "rc.avg.active" not in rec2.stats
    live = s.state(0)
    history = list(s.records(0))
    for ck, payloads in t.checkpoints:
        st = replay(ck, payloads, history, t.packets, cfg=cfg, bounds=s.bounds, merge_fn=fake_merge_class_ref(),
                    publish_fn=fake_publish_ref(), install_fn=fake_install_ref())
        assert st.digests() == live.digests()


def test_reset_zeroes_the_velocity_before_the_step():
    F = _F(4)
    u0 = 5.0 * F
    step = outer_step(u0, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_RDA,
                      controls=OuterMomentumControl(reset=True))
    torch.testing.assert_close(step.u_new, F)      # u := 0 -> cos 0 -> gate 0 -> u' = F, M = 0 (control)
    assert step.stats["M_norm"] == 0.0 and step.stats["rc_reset"] == 1.0
    cand = outer_step(u0, _merge(F), _cfg("candidate"), ControllerState(), version=1, cls=CLS_RDA,
                      controls=OuterMomentumControl(reset=True))
    torch.testing.assert_close(cand.u_new, F)      # candidate: u = 0 -> gate 1 -> M = 0.2 F
    torch.testing.assert_close(cand.M, 0.2 * F, rtol=1e-5, atol=1e-6)


def test_settlement_identities_hold_under_every_override():
    F = _F(5)
    dd = F.flip(0) * 0.3
    u0 = F * 0.5
    for ctrl in (OuterMomentumControl(mu=0.7), OuterMomentumControl(floor=2.0), OuterMomentumControl(force_apply=True),
                 OuterMomentumControl(mu=0.9, floor=1.0, force_apply=True, reset=True)):
        step = outer_step(u0, _merge(F, dd), _cfg(), ControllerState(), version=1, cls=CLS_RDA, controls=ctrl)
        torch.testing.assert_close(step.D, step.D_exact + 0.7 * step.M)
        torch.testing.assert_close(step.D_exact, 0.7 * (F + step.Dd_applied))
        assert float(step.Dd_applied.norm()) == pytest.approx(step.s_debt * float(dd.norm()), rel=1e-4)
        assert 0.0 <= step.s_debt <= 1.0
    with pytest.raises(ValueError):
        outer_step(u0, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_RDA, controls=SimpleNamespace(mu=5.0))


def test_avg_class_control_keeps_the_sensitive_scale():
    F = _F(6)
    u0 = F * 0.5
    base = outer_step(u0, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_AVG)
    assert base.stats["sens"] == 0.5 and base.stats["mu_eff"] == pytest.approx(0.1)
    step = outer_step(u0, _merge(F), _cfg(), ControllerState(), version=1, cls=CLS_AVG,
                      controls=OuterMomentumControl(mu=0.6))
    assert step.stats["mu_eff"] == pytest.approx(0.3)                          # 0.6 x gate 1 x sens 0.5


# --------------------------------------------------------------------------
# syncer integration: file -> override -> record pins -> replay; the guards
# --------------------------------------------------------------------------


def _raw_publish(pub_old, steps, cfg, *, views, version=None, bounds=None, rms_history=()):
    """A publish fake that survives non-finite values (the JSON fake cannot
    encode NaN): the blob is the raw fp32 delta bytes."""
    from mesh.runtime.trunk_client import fragment_digest_of

    delta = torch.zeros_like(pub_old, dtype=torch.float32)
    for cls in sorted(steps):
        delta = delta + steps[cls].D_exact + steps[cls].M
    pub_new = (pub_old.float() + delta).to(torch.bfloat16)
    return SimpleNamespace(blob=delta.numpy().tobytes(), pub_new=pub_new,
                           digest=fragment_digest_of({"pub": pub_new}), stats={"blob_bytes": delta.numel() * 4})


def _raw_install(pub_old, blob):
    import numpy as np

    delta = torch.from_numpy(np.frombuffer(bytes(blob), dtype=np.float32).copy())
    return (pub_old.float() + delta).to(torch.bfloat16)


def _syncer(tmp_path, *, bounds=None, controls_file=None, subdir="state", publish_fn=None, install_fn=None):
    from tests.runtime.test_trunk_syncer_s1a import (
        BOUNDS,
        NUMEL,
        RUN_EPOCH,
        FakeClock,
        FakeTransport,
        fake_install,
        fake_merge_class,
        fake_publish,
        fake_stats,
        loop_cfg,
        no_identity,
        roster_owners,
        throughput_for,
    )
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, TrunkSyncer

    roster = roster_owners(1, 2, 3, learners=(4,))
    transport = FakeTransport()
    clock = FakeClock()
    cfg = _cfg(min_cohort=3)
    states = {0: FragmentSyncState.genesis(0, torch.full((NUMEL,), 0.5, dtype=torch.bfloat16))}
    assert isinstance(states[0].ctl, ControllerState)
    state_dir = tmp_path / subdir
    state_dir.mkdir(exist_ok=True)
    s = TrunkSyncer(
        transport=transport, states=states, roster=roster, throughput=throughput_for(roster), bounds=bounds or BOUNDS,
        run_epoch=RUN_EPOCH, loop_cfg=loop_cfg(absolute_every=2), cfg=cfg, clock=clock,
        merge_fn=fake_merge_class, publish_fn=publish_fn or fake_publish, stats_fn=fake_stats, identity_fn=no_identity,
        install_fn=install_fn or fake_install, code_version="test", holder="syncer-test", state_dir=str(state_dir),
        runtime_controls_file=controls_file,
    )
    transport.syncer = s
    s.start()
    return s, transport, clock, cfg


def _round(s, t, clock, nodes=(1, 2, 3, 4), **kw):
    from tests.runtime.test_trunk_syncer_s1a import send

    for n in nodes:
        send(s, t, n, **kw)
    clock.advance(1.5)
    return s.tick()


def test_syncer_polls_the_state_dir_file_applies_pins_logs_each_application_and_replays(tmp_path, caplog):
    from mesh.runtime.trunk_syncer.syncer import replay
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE

    caplog.set_level(logging.INFO)
    s, t, clock, cfg = _syncer(tmp_path)
    file = s.runtime_controls.controls_file
    assert file == tmp_path / "state" / "runtime_controls.json"
    rec1 = _round(s, t, clock)[0]
    assert rec1.kind == KIND_UPDATE and not any(k.startswith("rc.") for k in rec1.stats)
    assert "rc_active" not in {k.split(".")[-1] for k in rec1.stats}
    # document lands: applied at the next close, pinned in the record, logged per application
    _write(file, _doc(1, {"outer_momentum": {"mu": 0.5, "force_apply": True}}))
    rec2 = _round(s, t, clock)[0]
    assert rec2.kind == KIND_UPDATE
    assert rec2.stats["rc.rda.active"] == 1.0 and rec2.stats["rc.rda.mu"] == 0.5 and rec2.stats["rc.rda.force"] == 1.0
    assert rec2.stats["rc.sequence"] == 1.0 and "rc.avg.active" not in rec2.stats
    assert rec2.stats["rda.step.rc_active"] == 1.0 and rec2.stats["rda.mu_max"] == 0.5
    assert s.metrics["trunk_runtime_controls_sequence"] == 1.0 and s.metrics["trunk_runtime_controls_active"] == 1.0
    overrides = [r.getMessage() for r in caplog.records if "runtime_controls_override=outer_momentum" in r.getMessage()]
    assert len(overrides) == 1 and "cls=rda" in overrides[0] and "mu=0.5" in overrides[0] and "sequence=1" in overrides[0]
    applied = [r.getMessage() for r in caplog.records if "runtime_controls_applied=" in r.getMessage()]
    assert len(applied) == 1
    rec3 = _round(s, t, clock)[0]
    overrides = [r.getMessage() for r in caplog.records if "runtime_controls_override=outer_momentum" in r.getMessage()]
    assert len(overrides) == 2 and f"version={rec3.version}" in overrides[-1]     # EVERY application, not on change
    # reset: applied exactly once per sequence, remembered by the committed record
    _write(file, _doc(2, {"outer_momentum": {"mu": 0.5, "reset": True}}))
    os.utime(file, ns=(10 ** 9, 10 ** 9))
    rec4 = _round(s, t, clock)[0]
    assert rec4.stats["rc.rda.reset"] == 1.0 and rec4.stats["rc.sequence"] == 2.0
    assert s._rc_reset_applied[(0, "rda")] == 2 and s.metrics["trunk_runtime_controls_reset"] == 1
    rec5 = _round(s, t, clock)[0]
    assert rec5.stats["rc.rda.reset"] == 0.0 and rec5.stats["rc.rda.mu"] == 0.5     # override stays, reset does not repeat
    # a fresh syncer restarted on the same records seeds the ledger (restart-safe idempotency)
    # cleared file -> inert again, bit-identical key set
    file.unlink()
    rec6 = _round(s, t, clock)[0]
    assert not any(k.startswith("rc.") for k in rec6.stats)
    # replay from every checkpoint reproduces the live state exactly, overrides included
    live = s.state(0)
    history = list(s.records(0))
    for ck, payloads in t.checkpoints:
        st = replay(ck, payloads, history, t.packets, cfg=cfg, bounds=s.bounds, merge_fn=fake_merge_class_ref(),
                    publish_fn=fake_publish_ref(), install_fn=fake_install_ref())
        assert st.digests() == live.digests()
        assert all(torch.equal(st.u[c], live.u[c]) for c in live.u)


def fake_merge_class_ref():
    from tests.runtime.test_trunk_syncer_s1a import fake_merge_class
    return fake_merge_class


def fake_publish_ref():
    from tests.runtime.test_trunk_syncer_s1a import fake_publish
    return fake_publish


def fake_install_ref():
    from tests.runtime.test_trunk_syncer_s1a import fake_install
    return fake_install


def test_syncer_reset_ledger_is_seeded_from_committed_records_after_a_restart(tmp_path):
    s, t, clock, cfg = _syncer(tmp_path)
    file = s.runtime_controls.controls_file
    _write(file, _doc(3, {"outer_momentum": {"reset": True}}))
    rec = _round(s, t, clock)[0]
    assert rec.stats["rc.rda.reset"] == 1.0
    # a second syncer over the same committed records (a restart) must not re-apply sequence 3's reset
    s2, t2, clock2, _ = _syncer(tmp_path, controls_file=str(file), subdir="state2")
    s2._records[0].extend(s.records(0))
    clock2.advance(1.5)
    s2._poll_runtime_controls(clock2())
    assert s2._rc_reset_applied[(0, "rda")] == 3
    controls, seq = s2._outer_controls_for(0)
    assert controls is None and seq == 3                     # reset consumed, nothing else set -> inert


def test_guard_nonfinite_still_halts_under_the_override(tmp_path):
    from mesh.runtime.trunk_syncer.wire import KIND_NOOP, REASON_HALT

    s, t, clock, cfg = _syncer(tmp_path, publish_fn=_raw_publish, install_fn=_raw_install)
    _write(s.runtime_controls.controls_file, _doc(1, {"outer_momentum": {"mu": 0.9, "force_apply": True, "floor": 1.0}}))
    s.state(0).u["rda"][0] = float("nan")
    rec = _round(s, t, clock)[0]
    assert rec.kind == KIND_NOOP and rec.reason == REASON_HALT
    assert s.metrics["trunk_halt:nonfinite"] == 1 and rec.stats["rc.rda.active"] == 1.0
    assert s.state(0).version == 1 and s.state(0).halts == 1


def test_guard_aggregate_bounds_still_halt_under_the_override(tmp_path):
    from mesh.runtime.canonical_root import Bounds
    from mesh.runtime.trunk_syncer.wire import KIND_NOOP, REASON_HALT

    tight = Bounds("t", max_offer_rms=10.0, max_offer_abs=100.0, max_aggregate_rms=1e-6, max_aggregate_abs=100.0,
                   max_cumulative_rms=1e6, cumulative_window=4)
    s, t, clock, cfg = _syncer(tmp_path, bounds=tight)
    _write(s.runtime_controls.controls_file, _doc(1, {"outer_momentum": {"floor": 4.0, "force_apply": True}}))
    rec = _round(s, t, clock)[0]
    assert rec.kind == KIND_NOOP and rec.reason == REASON_HALT
    assert s.metrics["trunk_halt:aggregate_rms_bound"] == 1 and rec.stats["rc.rda.active"] == 1.0


def test_guard_admission_fencing_is_untouched_by_the_override(tmp_path):
    from tests.runtime.test_trunk_syncer_s1a import make_env, send
    from mesh.runtime.trunk_syncer.wire import KIND_UPDATE

    s, t, clock, cfg = _syncer(tmp_path)
    _write(s.runtime_controls.controls_file, _doc(1, {"outer_momentum": {"mu": 0.9, "force_apply": True}}))
    good = [send(s, t, n) for n in (1, 3, 4)]
    bad_root = send(s, t, 2, digest="wrong")                    # fenced: built against a foreign head
    ahead, pk = make_env(2, 5, "future", rda=[0.1] * 8, offer_id="ahead")
    t.push(ahead, pk)                                           # unknown (future) version
    clock.advance(150.0)                                        # past the period budget: hard close
    rec = s.tick()[0]
    assert rec.kind == KIND_UPDATE and rec.stats["rc.rda.active"] == 1.0
    rows = {r.offer_id: r.disposition for r in rec.contributors}
    assert rows[bad_root.offer_id] == "rejected:wrong_root" and "ahead" not in rows
    assert all(rows[e.offer_id] == "accepted" for e in good)
    assert s.metrics["trunk_refused:wrong_root"] == 1 and s.metrics["trunk_refused:unknown_version"] == 1


def test_guard_forced_cancelled_round_with_zero_velocity_stays_a_zero_update(tmp_path):
    from tests.runtime.test_trunk_syncer_s1a import send
    from mesh.runtime.trunk_syncer.wire import KIND_NOOP, REASON_COHORT

    s, t, clock, cfg = _syncer(tmp_path)
    _write(s.runtime_controls.controls_file, _doc(1, {"outer_momentum": {"force_apply": True, "mu": 0.9}}))
    v = [0.01 * (k + 1) for k in range(8)]
    neg = [-x for x in v]
    w = [0.02] * 8
    negw = [-x for x in w]
    for n, (r, a) in zip((1, 2, 3, 4), ((v, w), (neg, negw), (v, w), (neg, negw))):
        send(s, t, n, rda=r, rda_debt=None, avg=a)
    clock.advance(1.5)
    rec = s.tick()[0]
    assert rec.kind == KIND_NOOP and rec.reason == REASON_COHORT and rec.stats["zero_update"] == 1.0
    assert all(not bool(u.any()) for u in s.state(0).u.values())


def test_syncer_logs_that_expires_step_is_not_evaluable_and_honours_ttl(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    s, t, clock, cfg = _syncer(tmp_path)
    rc = s.runtime_controls
    rc._clock = lambda: ISSUED_EPOCH + 5
    _write(rc.controls_file, _doc(1, {"outer_momentum": {"mu": 0.5, "expires_step": 10, "ttl_s": 10}}))
    rec = _round(s, t, clock)[0]
    assert rec.stats["rc.rda.mu"] == 0.5
    assert any("runtime_controls_expiry_step_unavailable" in r.getMessage() for r in caplog.records)
    rc._clock = lambda: ISSUED_EPOCH + 11
    rec2 = _round(s, t, clock)[0]
    assert "rc.rda.mu" not in rec2.stats                        # ttl expired: inert again


# --------------------------------------------------------------------------
# checkpoint request through the save schedule
# --------------------------------------------------------------------------


def test_plan_checkpoint_entries_makes_the_step_a_save_and_restores_the_cadence():
    from mesh.runtime.save_schedule import is_save_step, next_save_step

    planned = plan_checkpoint_entries(4608, (), 1536)
    assert planned is None                                      # 4608 = 3 x 1536: already a save step
    planned = plan_checkpoint_entries(5120, (), 1536)
    assert [e.pair() for e in planned] == [[5120, 5120], [5632, 1536]]
    assert is_save_step(5120, planned, 1536) and not is_save_step(5632, planned, 1536)
    assert next_save_step(4608, planned, 1536) == 5120 and next_save_step(5120, planned, 1536) == 6144
    # an existing cadence change after S is kept; the restore uses the cadence in force at S + 512
    base = (ScheduleEntry(3072, 3072), ScheduleEntry(9216, 6144))
    planned = plan_checkpoint_entries(7680, base, 1536)
    assert [e.pair() for e in planned] == [[3072, 3072], [7680, 7680], [8192, 3072], [9216, 6144]]
    # after 7680 the 3072 cadence resumes at 8192; 9216 is under the 6144 entry (not a multiple) -> 12288
    assert next_save_step(6144, planned, 1536) == 7680 and next_save_step(7680, planned, 1536) == 12288
    assert plan_checkpoint_entries(5120, (), 0) is None         # learner
    with pytest.raises(ValueError):
        plan_checkpoint_entries(5000, (), 1536)


def test_checkpoint_request_rewrites_the_schedule_file_once_and_refuses_late_requests(tmp_path):
    lines = _Log()
    sched = SaveSchedule(1536, tmp_path / "save_schedule.json", rank=0, log=lines, poll_every=1)
    assert checkpoint_request_verdict(5120, 5120) == "past" and checkpoint_request_verdict(5120, 5000) == "too_close"
    assert schedule_checkpoint_request(5120, save_schedule=sched, completed=5000, log=lines) == "too_close"
    assert schedule_checkpoint_request(512, save_schedule=sched, completed=600, log=lines) == "past"
    assert not (tmp_path / "save_schedule.json").exists()
    assert sum("runtime_controls_checkpoint_REJECTED" in line for line in lines) == 2
    assert schedule_checkpoint_request(5120, save_schedule=sched, completed=100, log=lines) == "scheduled"
    entries = parse_schedule_text((tmp_path / "save_schedule.json").read_bytes())
    assert [e.pair() for e in entries] == [[5120, 5120], [5632, 1536]]
    assert sched.poll(101) is True and sched.is_save_step(5120) and sched.next_save_step(4608) == 5120
    assert sched.is_lead_step(5120 - 14, 14)
    assert schedule_checkpoint_request(5120, save_schedule=sched, completed=102, log=lines) == "already"
    # a second request merges with the file's content
    assert schedule_checkpoint_request(6656, save_schedule=sched, completed=103, log=lines) == "scheduled"
    entries = parse_schedule_text((tmp_path / "save_schedule.json").read_bytes())
    assert [e.pair() for e in entries] == [[5120, 5120], [5632, 1536], [6656, 6656], [7168, 1536]]
    learner = SaveSchedule(0, tmp_path / "learner.json", rank=0, log=lines)
    assert schedule_checkpoint_request(5120, save_schedule=learner, completed=100, log=lines) == "learner"


# --------------------------------------------------------------------------
# governor verdict / accum / log appliers
# --------------------------------------------------------------------------


class _Controller:
    def __init__(self, steps):
        self.steps = dict(steps)

    def peer_step_rows(self):
        return {n: (s, time.time()) for n, s in self.steps.items()}

    def peer_fleet_steps(self, *, fresh_s=120.0, rows=None):
        return {n: e[0] for n, e in (rows or self.peer_step_rows()).items()}


def test_fleet_min_and_governor_verdict():
    ctl = _Controller({0: 300, 1: 100, 2: 90, 5: 10})
    assert fleet_min_step(ctl, own_node=0, owner_nodes=3) == (90, 2)             # own dropped, learner 5 dropped
    assert fleet_min_step(ctl, own_node=0, owner_node_ids={1}) == (100, 1)
    assert fleet_min_step(None, own_node=0) == (None, 0)
    assert fleet_min_step(_Controller({0: 300}), own_node=0) == (None, 0)
    entry = GovernorControl(hold_ahead_steps=64)
    v = governor_verdict(entry, completed=300, controller=ctl, own_node=0, owner_nodes=3)
    assert v == {"hold": True, "reason": "ahead", "fleet_min": 90, "gap": 210, "peers_fresh": 2}
    v = governor_verdict(entry, completed=150, controller=ctl, own_node=0, owner_nodes=3)
    assert v["hold"] is False and v["reason"] == "within" and v["gap"] == 60
    v = governor_verdict(entry, completed=300, controller=None, own_node=0)
    assert v["hold"] is False and v["reason"] == "no_data"                       # fail open
    assert governor_verdict(GovernorControl(pause=True), completed=1, controller=None, own_node=0)["reason"] == "pause"
    assert governor_verdict(None, completed=1, controller=ctl, own_node=0)["hold"] is False
    assert governor_verdict(GovernorControl(), completed=1, controller=ctl, own_node=0)["hold"] is False


def test_apply_accum_controls_sets_and_restores():
    wiring = SimpleNamespace(source=SimpleNamespace(target_multiplier=1.0), freeze=None)
    assert apply_accum_controls(GovernorControl(accum_target_multiplier=0.8, accum_freeze=12), wiring) == {
        "accum_target_multiplier": 0.8, "accum_freeze": 12}
    assert wiring.source.target_multiplier == 0.8 and wiring.freeze == 12
    apply_accum_controls(None, wiring)
    assert wiring.source.target_multiplier == 1.0 and wiring.freeze is None
    assert apply_accum_controls(GovernorControl(accum_freeze=3), None)["accum_freeze"] == 3   # no wiring: no raise


class _Quiesce:
    def __init__(self):
        self.depth = 0
        self.enters = 0

    def enter(self):
        self.depth += 1
        self.enters += 1

    def exit(self):
        self.depth = 0


def _trainer(tmp_path, *, controller=None, accum_align=None, clock=None, sleep_fn=None, log_every=10):
    lines = _Log()
    file = tmp_path / "runtime_controls.json"
    now = {"t": ISSUED_EPOCH + 1.0}
    clock = clock or (lambda: now["t"])
    rc = RuntimeControls(file, rank=0, log=lines, poll_every=1, clock=clock)
    sched = SaveSchedule(1536, tmp_path / "save_schedule.json", rank=0, log=lines, poll_every=1)
    args = SimpleNamespace(log_every=log_every)
    quiesce = _Quiesce()
    tc = TrainerControls(
        rc, save_schedule=sched, args=args, rank=0, world_size=1, device=torch.device("cpu"), broadcast=False,
        log=lines, quiesce_clock=quiesce, accum_align=accum_align, controller=controller, own_node=0, owner_nodes=3,
        sleep_fn=sleep_fn or (lambda s: now.__setitem__("t", now["t"] + s)), clock=clock, hold_poll_s=20.0,
    )
    return tc, rc, sched, args, quiesce, lines, file, now


def test_trainer_step_top_applies_log_accum_checkpoint_and_is_inert_without_a_file(tmp_path):
    wiring = SimpleNamespace(source=SimpleNamespace(target_multiplier=1.0), freeze=None)
    tc, rc, sched, args, quiesce, lines, file, now = _trainer(tmp_path, accum_align=wiring)
    out = tc.step_top(1)
    assert out == {"changed": False, "active": [], "held_s": 0.0, "accum_freeze": None} and args.log_every == 10
    assert tc.step_metrics(1)["runtime_controls.active_entries"] == 0.0
    _write(file, _doc(1, {
        "log": {"log_every": 1, "extra_keys": ["loss", "missing"]},
        "governor": {"accum_target_multiplier": 0.5, "accum_freeze": 7},
        "checkpoint": {"request_step": 5120},
    }))
    out = tc.step_top(2)
    assert out["changed"] and out["active"] == ["checkpoint", "governor", "log"] and out["held_s"] == 0.0
    assert args.log_every == 1 and tc.extra_keys == ("loss", "missing")
    assert wiring.source.target_multiplier == 0.5 and wiring.freeze == 7
    assert out["accum_freeze"] == 7
    assert [e.pair() for e in parse_schedule_text((tmp_path / "save_schedule.json").read_bytes())] == [[5120, 5120], [5632, 1536]]
    assert any(line.startswith("runtime_controls_applied=") for line in lines)
    tc.print_extra({"loss": 2.5, "other": 1}, 2)
    assert lines[-1] == 'runtime_controls_extra={"loss": 2.5, "missing": null, "step": 2}'
    metrics = tc.step_metrics(2)
    assert metrics["runtime_controls.sequence"] == 1.0 and metrics["runtime_controls.active_entries"] == 3.0
    assert metrics["runtime_controls.governor_active"] == 1.0
    # the checkpoint request is applied once; the file is not rewritten again on later steps
    stamp = (tmp_path / "save_schedule.json").stat().st_mtime_ns
    tc.step_top(3)
    assert (tmp_path / "save_schedule.json").stat().st_mtime_ns == stamp
    # clearing restores the launch log cadence and the aligner defaults
    file.unlink()
    out = tc.step_top(4)
    assert out["active"] == [] and args.log_every == 10 and tc.extra_keys == ()
    assert wiring.source.target_multiplier == 1.0 and wiring.freeze is None
    assert out["accum_freeze"] is None
    assert quiesce.enters == 0


def test_trainer_governor_unavailable_without_the_aligner_is_logged_once(tmp_path):
    tc, rc, sched, args, quiesce, lines, file, now = _trainer(tmp_path, accum_align=None)
    _write(file, _doc(1, {"governor": {"accum_freeze": 7}}))
    tc.step_top(1)
    tc.step_top(2)
    assert sum("runtime_controls_governor_unavailable" in line for line in lines) == 1


def test_trainer_pause_holds_at_the_boundary_until_the_file_clears(tmp_path):
    tc, rc, sched, args, quiesce, lines, file, now = _trainer(tmp_path)
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        now["t"] += s
        if len(sleeps) == 3:
            file.unlink()                                       # operator clears the pause

    tc.sleep_fn = sleep
    _write(file, _doc(1, {"governor": {"pause": True}}))
    out = tc.step_top(5)
    assert out["held_s"] == pytest.approx(60.0) and sleeps == [20.0, 20.0, 20.0]
    assert tc.holds == 1 and quiesce.enters == 1 and quiesce.depth == 0
    entered = [line for line in lines if line.startswith("runtime_controls_hold_ENTERED=")]
    released = [line for line in lines if line.startswith("runtime_controls_hold_RELEASED=")]
    assert len(entered) == 1 and json.loads(entered[0].split("=", 1)[1])["reason"] == "pause"
    assert len(released) == 1 and json.loads(released[0].split("=", 1)[1])["held_s"] == 60.0
    assert rc.active(5) == {} and tc.step_top(6)["held_s"] == 0.0


def test_trainer_pause_expires_by_ttl_and_hold_ahead_releases_when_the_fleet_catches_up(tmp_path):
    ctl = _Controller({0: 500, 1: 100, 2: 480})           # node 1 is the laggard; node 2 is within the bound
    tc, rc, sched, args, quiesce, lines, file, now = _trainer(tmp_path, controller=ctl)
    _write(file, _doc(1, {"governor": {"pause": True, "ttl_s": 50}}))
    out = tc.step_top(5)                                        # now = issued + 1 -> expires after 3 sleeps
    assert out["held_s"] == pytest.approx(60.0) and quiesce.depth == 0
    # hold-ahead: own step 500 vs fleet min 100 -> gap 400 > 64 -> hold; the slow peer advances during the hold
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        now["t"] += s
        ctl.steps[1] = 100 + 150 * len(sleeps)                  # 250, 400, 450 -> gap 50 <= 64 releases

    tc.sleep_fn = sleep
    _write(file, _doc(2, {"governor": {"hold_ahead_steps": 64}}))
    os.utime(file, ns=(10 ** 9, 10 ** 9))
    out = tc.step_top(500)
    assert out["held_s"] == pytest.approx(60.0) and len(sleeps) == 3
    entered = json.loads([line for line in lines if line.startswith("runtime_controls_hold_ENTERED=")][-1].split("=", 1)[1])
    assert entered["reason"] == "ahead" and entered["fleet_min"] == 100 and entered["gap"] == 400
    assert tc.step_top(501)["held_s"] == 0.0                    # within the bound now
    # no fresh data: never holds (fail open)
    tc.controller = None
    assert tc.step_top(502)["held_s"] == 0.0


def test_trainer_hold_verdict_is_broadcast_from_rank0_on_every_step(tmp_path):
    """World size 2 with a fake dist: rank 1 follows rank 0's verdict; the
    broadcast runs every step whatever the document says."""
    calls = []

    class _Dist:
        def broadcast(self, tensor, src=0, group=None):
            calls.append(("broadcast", int(tensor[0])))

        def all_reduce(self, tensor, op=None, group=None):
            calls.append(("all_reduce", int(tensor[0])))

        class ReduceOp:
            SUM = "sum"

    lines = _Log()
    rc = RuntimeControls(tmp_path / "runtime_controls.json", rank=1, log=lines, poll_every=1)
    tc = TrainerControls(
        rc, save_schedule=SaveSchedule(0, None, rank=1, log=lines), args=SimpleNamespace(log_every=1), rank=1,
        world_size=2, device=torch.device("cpu"), broadcast=False, log=lines, dist_module=_Dist(),
    )
    tc.broadcast = True
    # rank 1 never reads the file; its verdict broadcast is joined regardless
    held = tc._hold(1, {})
    assert held == 0.0 and calls == [("broadcast", 0)]


# ------------------------------------------------ expert_repair (2026-09-09) --


def test_parse_expert_repair_entry_selectors_and_expiry():
    from mesh.runtime.runtime_controls import (
        ENTRY_EXPERT_REPAIR,
        ExpertRepairControl,
        MAX_REPAIR_SELECTORS,
        parse_entry,
    )

    entry = parse_entry(ENTRY_EXPERT_REPAIR, {
        "force_keyframe": ["owner:12", "moe3.expert99", "owner:12"], "resync": ["all"], "ttl_s": 60,
    })
    assert isinstance(entry, ExpertRepairControl)
    assert entry.force_keyframe == ("owner:12", "moe3.expert99") and entry.resync == ("all",)
    assert entry.overrides()
    assert entry.active(step=5, now=ISSUED_EPOCH + 10, issued_at=ISSUED_EPOCH)
    assert not entry.active(step=5, now=ISSUED_EPOCH + 61, issued_at=ISSUED_EPOCH)
    assert not parse_entry(ENTRY_EXPERT_REPAIR, {}).overrides()
    for bad in (
        {"force_keyframe": ["owner:x"]},
        {"force_keyframe": "all"},
        {"resync": ["moe3.expert"]},
        {"resync": ["all"] * (MAX_REPAIR_SELECTORS + 1)},
        {"unknown": 1},
    ):
        with pytest.raises(ControlsError):
            parse_entry(ENTRY_EXPERT_REPAIR, bad)


def test_resolve_repair_selectors_by_owner_key_and_all():
    from mesh.runtime.runtime_controls_trainer import resolve_repair_selectors

    keys = ["moe0.expert1", "moe0.expert9", "moe1.expert17"]
    owner_of = {"moe0.expert1": 0, "moe0.expert9": 1, "moe1.expert17": 2}.get
    assert resolve_repair_selectors(("all",), keys, owner_of) == keys
    assert resolve_repair_selectors(("owner:1",), keys, owner_of) == ["moe0.expert9"]
    assert resolve_repair_selectors(("moe1.expert17", "owner:0"), keys, owner_of) == ["moe0.expert1", "moe1.expert17"]
    assert resolve_repair_selectors((), keys, owner_of) == []
    assert resolve_repair_selectors(("owner:9",), keys, owner_of) == []


def test_trainer_expert_repair_applies_once_per_sequence_and_logs(tmp_path):
    from mesh.runtime.runtime_controls_trainer import ExpertRepairHooks

    tc, rc, sched, args, quiesce, lines, file, now = _trainer(tmp_path)
    forced: list = []
    resynced: list = []
    owned = ["moe0.expert1", "moe0.expert9"]
    others = ["moe0.expert17", "moe0.expert25"]
    owner_of = {"moe0.expert1": 0, "moe0.expert9": 0, "moe0.expert17": 2, "moe0.expert25": 3}.get
    tc.expert_repair = ExpertRepairHooks(
        all_keys=lambda: owned + others, owned_keys=lambda: owned, owner_node_of=owner_of,
        force_keyframe=lambda keys: forced.append(list(keys)) or len(keys),
        resync=lambda keys: resynced.append(list(keys)) or len(keys),
    )
    _write(file, _doc(1, {"expert_repair": {"force_keyframe": ["owner:0", "owner:2"], "resync": ["owner:2"]}}))
    tc.step_top(1)
    # Owners act on force_keyframe for keys they OWN only; resync never touches owned keys.
    assert forced == [owned] and resynced == [["moe0.expert17"]]
    assert sum("runtime_controls_expert_repair step=1" in line for line in lines) == 1
    assert "force_keyframe=2/2 resync=1/1" in "".join(lines)
    tc.step_top(2)
    assert forced == [owned] and resynced == [["moe0.expert17"]]   # once per sequence
    _write(file, _doc(2, {"expert_repair": {"resync": ["all"]}}))
    tc.step_top(3)
    assert resynced == [["moe0.expert17"], others]
    assert tc.step_metrics(3)["runtime_controls.expert_repairs_applied"] == 2.0
    # Without an expert lane the entry is reported unavailable once per sequence.
    tc.expert_repair = None
    _write(file, _doc(3, {"expert_repair": {"force_keyframe": ["all"]}}))
    tc.step_top(4)
    tc.step_top(5)
    assert sum("runtime_controls_expert_repair_unavailable" in line for line in lines) == 1


def test_expert_repair_hooks_from_controller_resolve_ownership_and_dispatch():
    from types import SimpleNamespace

    from mesh.runtime.async_expert_state import ExpertStateKey
    from mesh.runtime.runtime_controls_trainer import ExpertRepairHooks, apply_expert_repair
    from mesh.runtime.runtime_controls import ENTRY_EXPERT_REPAIR, parse_entry

    keys = [ExpertStateKey(0, 1), ExpertStateKey(0, 9), ExpertStateKey(1, 17)]
    scheduled: list = []
    rerooted: list = []
    # composer 1 of a 24-composer world (3 nodes x span 8); physical_owner
    # = expert_id % 24 -> owner composer 1 owns expert 1 and 9? (9 % 24 = 9).
    bridge = SimpleNamespace(_locations={k: (0, k.expert_id) for k in keys}, world_size=24, composer_id=1)
    receiver = SimpleNamespace(force_reroot=lambda ks: rerooted.extend(ks) or len(ks))
    controller = SimpleNamespace(
        bridge=bridge, state_receiver=receiver,
        schedule_repair_keyframe=lambda key: scheduled.append(key) or True,
    )
    hooks = ExpertRepairHooks.from_controller(controller, node_span=8)
    assert hooks is not None
    assert hooks.owned_keys() == ["moe0.expert1"]
    assert hooks.owner_node_of("moe0.expert9") == 1 and hooks.owner_node_of("moe1.expert17") == 2
    entry = parse_entry(ENTRY_EXPERT_REPAIR, {"force_keyframe": ["all"], "resync": ["owner:2"]})
    counts = apply_expert_repair(entry, hooks)
    assert scheduled == [ExpertStateKey(0, 1)] and rerooted == [ExpertStateKey(1, 17)]
    assert counts == {"force_selected": 1, "force_applied": 1, "resync_selected": 1, "resync_applied": 1}
    assert ExpertRepairHooks.from_controller(None) is None


# --------------------------------------------------------------------------
# ``lr`` entry (2026-09-14): the live learning-rate multiplier
# --------------------------------------------------------------------------


def test_parse_lr_entry_range_and_unknown_keys():
    from mesh.runtime.runtime_controls import LRControl, LR_MULTIPLIER_MAX, parse_entry

    entry = parse_entry("lr", {"multiplier": 0.7, "ttl_s": 60})
    assert isinstance(entry, LRControl) and entry.multiplier == 0.7 and entry.ttl_s == 60.0 and entry.overrides
    assert parse_entry("lr", {"multiplier": None}).multiplier is None
    assert not parse_entry("lr", {"multiplier": 1.0}).overrides
    ext = parse_entry("lr", {"multiplier": 0.7, "expert_multiplier": 0.5, "shape": "cosine", "horizon_tokens": 6e12, "min_ratio": 0.15})
    assert ext.expert_multiplier == 0.5 and ext.shape == "cosine" and ext.horizon_tokens == 6e12 and ext.min_ratio == 0.15 and ext.overrides
    assert parse_entry("lr", {"expert_multiplier": 0.5}).overrides                      # the expert knob alone overrides
    assert parse_entry("lr", {"shape": "linear", "horizon_tokens": 2e12}).min_ratio is None  # trainer default 0.1
    for bad in ({"multiplier": 0}, {"multiplier": -0.5}, {"multiplier": LR_MULTIPLIER_MAX + 0.01},
                {"multiplier": "0.7"}, {"mult": 0.7}, {"multiplier": float("nan")},
                {"expert_multiplier": 0}, {"shape": "step", "horizon_tokens": 1e12}, {"shape": "cosine"},
                {"horizon_tokens": 1e12}, {"shape": "cosine", "horizon_tokens": 1e12, "min_ratio": 1.5}):
        with pytest.raises(rc_mod.ControlsError):
            parse_entry("lr", bad)
    # the document round-trips through render/parse with the entry kept
    doc = rc_mod.parse_controls_text(rc_mod.render_controls(_doc(3, {"lr": {"multiplier": 0.7}})))
    assert doc.entries["lr"].multiplier == 0.7


def test_trainer_lr_multiplier_reaches_the_sink_once_per_change_and_restores_the_schedule(tmp_path):
    lines = _Log()
    file = tmp_path / "runtime_controls.json"
    now = {"t": ISSUED_EPOCH + 1.0}
    clock = lambda: now["t"]  # noqa: E731
    rc = RuntimeControls(file, rank=0, log=lines, poll_every=1, clock=clock)
    sched = SaveSchedule(1536, tmp_path / "save_schedule.json", rank=0, log=lines, poll_every=1)
    sink_calls = []
    tc = TrainerControls(
        rc, save_schedule=sched, args=SimpleNamespace(log_every=10), rank=0, world_size=1,
        device=torch.device("cpu"), broadcast=False, log=lines, quiesce_clock=_Quiesce(), own_node=0,
        owner_nodes=3, clock=clock, sleep_fn=lambda s: now.__setitem__("t", now["t"] + s),
        lr_sink=lambda spec: sink_calls.append(spec["multiplier"]),
    )
    # No accepted document: the launch/restored multiplier is kept without a sink call.
    tc.step_top(1)
    assert tc.lr_multiplier == 1.0 and sink_calls == []
    assert tc.step_metrics(1)["runtime_controls.lr_multiplier"] == 1.0
    _write(file, _doc(1, {"lr": {"multiplier": 0.7}}))
    out = tc.step_top(2)
    assert out["active"] == ["lr"] and tc.lr_multiplier == 0.7 and sink_calls == [0.7]
    assert any(line.startswith("runtime_controls_lr step=2 sequence=1 multiplier=0.7") for line in lines)
    # unchanged document: no repeated sink call
    tc.step_top(3)
    assert sink_calls == [0.7]
    assert tc.step_metrics(3)["runtime_controls.lr_multiplier"] == 0.7
    # a newer document with a different value is applied once
    _write(file, _doc(2, {"lr": {"multiplier": 0.49, "expires_step": 5}}))
    tc.step_top(4)
    assert tc.lr_multiplier == 0.49 and sink_calls == [0.7, 0.49]
    # expiry by step restores the sealed schedule (1.0) and logs it
    tc.step_top(6)
    assert tc.lr_multiplier == 1.0 and sink_calls == [0.7, 0.49, 1.0]
    assert any("runtime_controls_lr step=6" in line and "entry cleared" in line for line in lines)
    # clearing the file with the multiplier already at 1.0 does not re-fire the sink
    _write(file, _doc(3, {"lr": {"multiplier": 0.5}}))
    tc.step_top(7)
    assert sink_calls[-1] == 0.5
    file.unlink()
    tc.step_top(8)
    assert tc.lr_multiplier == 1.0 and sink_calls[-1] == 1.0 and len(sink_calls) == 5


def test_trainer_lr_sink_failure_is_logged_and_never_raises(tmp_path):
    lines = _Log()
    file = tmp_path / "runtime_controls.json"
    now = {"t": ISSUED_EPOCH + 1.0}
    clock = lambda: now["t"]  # noqa: E731
    rc = RuntimeControls(file, rank=0, log=lines, poll_every=1, clock=clock)
    sched = SaveSchedule(1536, tmp_path / "save_schedule.json", rank=0, log=lines, poll_every=1)

    def sink(value):
        raise RuntimeError("boom")

    tc = TrainerControls(
        rc, save_schedule=sched, args=SimpleNamespace(log_every=10), rank=0, world_size=1,
        device=torch.device("cpu"), broadcast=False, log=lines, quiesce_clock=_Quiesce(), own_node=0,
        owner_nodes=3, clock=clock, lr_sink=sink,
    )
    _write(file, _doc(1, {"lr": {"multiplier": 0.7}}))
    tc.step_top(1)
    assert any(line.startswith("runtime_controls_lr_FAILED") for line in lines)


def test_trainer_lr_expert_multiplier_and_shape_reach_the_sink_as_a_spec(tmp_path):
    lines = _Log()
    file = tmp_path / "runtime_controls.json"
    now = {"t": ISSUED_EPOCH + 1.0}
    clock = lambda: now["t"]  # noqa: E731
    rc = RuntimeControls(file, rank=0, log=lines, poll_every=1, clock=clock)
    sched = SaveSchedule(1536, tmp_path / "save_schedule.json", rank=0, log=lines, poll_every=1)
    specs = []
    tc = TrainerControls(
        rc, save_schedule=sched, args=SimpleNamespace(log_every=10), rank=0, world_size=1,
        device=torch.device("cpu"), broadcast=False, log=lines, quiesce_clock=_Quiesce(), own_node=0,
        owner_nodes=3, clock=clock, lr_sink=specs.append,
    )
    _write(file, _doc(1, {"lr": {"expert_multiplier": 0.5, "shape": "cosine", "horizon_tokens": 6e12, "min_ratio": 0.15}}))
    tc.step_top(1)
    assert specs[-1] == {"controls_sequence": 1, "multiplier": 1.0, "expert_multiplier": 0.5, "shape": "cosine", "horizon_tokens": 6e12, "min_ratio": 0.15}
    assert tc.expert_lr_multiplier == 0.5 and tc.lr_shape_active
    m = tc.step_metrics(1)
    assert m["runtime_controls.expert_lr_multiplier"] == 0.5 and m["runtime_controls.lr_shape_active"] == 1.0
    tc.step_top(2)
    assert len(specs) == 1                       # unchanged document: no repeat
    file.unlink()
    tc.step_top(3)
    assert specs[-1]["expert_multiplier"] == 1.0 and specs[-1]["shape"] is None and not tc.lr_shape_active


# --------------------------------------------------------------------------
# Review round-3 #7: the FIRST sync of a process reads the document even when the
# resume step is not a multiple of poll_every (rank 0's reader ran after the
# first-poll flag was raised and skipped; the empty document then cleared a
# restored LR override on every rank).
# --------------------------------------------------------------------------


def _gloo_first_poll_worker(rank, world_size, init_file, tmp, result_dir):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=120))
    try:
        file = Path(tmp) / ("runtime_controls.json" if rank == 0 else f"absent_r{rank}.json")
        if rank == 0:
            _write(file, _doc(7, {"lr": {"multiplier": 0.5, "shape": "cosine", "horizon_tokens": 2e12,
                                          "min_ratio": 0.1}}))
        lines = []
        rc = RuntimeControls(file, rank=rank, log=lines.append, poll_every=10, clock=lambda: ISSUED_EPOCH)
        trace = []
        for step in (101, 102, 110):                              # a resume at completed step 101
            changed = sync_across_ranks(rc, step, rank=rank, world_size=world_size,
                                        device=torch.device("cpu"), group=None, broadcast=True)
            active = rc.active(step)
            trace.append([step, int(changed), rc.version, rc.sequence, sorted(active),
                          getattr(active.get("lr"), "multiplier", None), rc._polls])
        Path(result_dir, f"r{rank}.json").write_text(json.dumps({"trace": trace, "lines": lines}))
    finally:
        dist.destroy_process_group()


def test_gloo_first_sync_reads_the_document_at_a_non_poll_step(tmp_path):
    import multiprocessing

    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("gloo unavailable")
    if "spawn" not in multiprocessing.get_all_start_methods():
        pytest.skip("spawn unavailable")
    import torch.multiprocessing as mp

    result_dir = tmp_path / "results"
    result_dir.mkdir()
    mp.spawn(_gloo_first_poll_worker, args=(2, str(tmp_path / "gloo-init"), str(tmp_path), str(result_dir)),
             nprocs=2, join=True)
    r0, r1 = (json.loads((result_dir / f"r{r}.json").read_text()) for r in range(2))
    assert [row[:6] for row in r0["trace"]] == [row[:6] for row in r1["trace"]], "rank 1 disagrees with rank 0"
    first = r0["trace"][0]
    assert first[0] == 101 and first[1] == 1 and first[3] == 7 and first[4] == ["lr"] and first[5] == 0.5
    assert r0["trace"][0][6] == 1 and r0["trace"][1][6] == 1 and r0["trace"][2][6] == 2   # 101 polled, 102 not, 110 polled


def test_first_poll_retries_a_transient_stat_error(tmp_path, monkeypatch):
    file = tmp_path / "runtime_controls.json"
    _write(file, _doc(3, {"log": {"log_every": 1}}))
    lines = []
    rc = RuntimeControls(file, rank=0, log=lines.append, poll_every=10, clock=lambda: ISSUED_EPOCH)
    real_stat = os.stat
    calls = {"n": 0}

    def flaky(path, *a, **k):
        if str(path) == str(file):
            calls["n"] += 1
            if calls["n"] == 1:
                raise PermissionError("transient")
        return real_stat(path, *a, **k)

    monkeypatch.setattr(rc_mod.os, "stat", flaky)
    monkeypatch.setattr(rc_mod.time, "sleep", lambda s: None)
    assert rc.poll(101) is True                                     # first poll: retried, document accepted
    assert rc.sequence == 3 and calls["n"] == 2
    assert not any("runtime_controls_stat_FAILED" in line for line in lines)
    calls["n"] = 0
    monkeypatch.setattr(rc_mod.os, "stat", lambda path, *a, **k: (_ for _ in ()).throw(PermissionError("x"))
                        if str(path) == str(file) else real_stat(path, *a, **k))
    assert rc.poll(110) is False                                    # later polls: one attempt, logged
    assert any("runtime_controls_stat_FAILED" in line for line in lines)


# --------------------------------------------------------------------------
# Review round-4: (a) an UNREAD document is not a clear (FLAG_UNREAD on the wire keeps every rank's applied
# controls until a poll succeeds); (b) a document accepted during a governor hold reaches every rank at the
# next loop-top sync regardless of poll_every (force_next_sync).
# --------------------------------------------------------------------------


class _FakeDist:
    """Single-process stand-in for the rank-0 side of the collectives (no group, no peers)."""

    class ReduceOp:
        SUM = "sum"

    @staticmethod
    def broadcast(tensor, src=0, group=None):
        return None

    @staticmethod
    def all_reduce(tensor, op=None, group=None):
        return None


def test_unread_first_poll_rides_the_wire_and_keeps_applied_controls(tmp_path, monkeypatch):
    import torch.distributed as dist_mod

    file = tmp_path / "runtime_controls.json"
    _write(file, _doc(3, {"lr": {"multiplier": 0.5}}))
    lines = []
    rc = RuntimeControls(file, rank=0, log=lines.append, poll_every=10, clock=lambda: ISSUED_EPOCH)
    real_stat = os.stat
    broken = {"on": True}

    def flaky(path, *a, **k):
        if str(path) == str(file) and broken["on"]:
            raise PermissionError("transient")
        return real_stat(path, *a, **k)

    monkeypatch.setattr(rc_mod.os, "stat", flaky)
    monkeypatch.setattr(rc_mod.time, "sleep", lambda s: None)
    for name in ("broadcast", "all_reduce", "ReduceOp"):
        monkeypatch.setattr(dist_mod, name, getattr(_FakeDist, name), raising=False)
    header_seen = []
    real_buffers = rc.buffers

    def buffers(device=None):
        b = real_buffers(device)
        header_seen.append(b["header"])
        return b

    monkeypatch.setattr(rc, "buffers", buffers)
    # first sync at a non-multiple step: every read attempt fails -> UNREAD on the wire, nothing applied/cleared
    assert sync_across_ranks(rc, 101, rank=0, world_size=8, device=torch.device("cpu"), group=None, broadcast=True) is False
    assert rc.read_unconfirmed and int(header_seen[-1][1]) == rc_mod.FLAG_UNREAD
    assert any("UNCONFIRMED" in line for line in lines)
    # the trainer glue keeps the applied LR (a restored override) instead of clearing it
    from mesh.runtime.runtime_controls_trainer import TrainerControls  # noqa: F401  (import check)

    calls = []
    glue = _glue_for(rc, calls)
    glue._apply_lr(rc.active(101), 101)
    assert calls == [] and any("runtime_controls_lr_UNCONFIRMED" in line for line in lines)
    # non-poll steps stay silent; a SECOND failing poll step keeps UNREAD (Review round 5: no clear in between)
    assert sync_across_ranks(rc, 102, rank=0, world_size=8, device=torch.device("cpu"), group=None, broadcast=True) is False
    assert sync_across_ranks(rc, 110, rank=0, world_size=8, device=torch.device("cpu"), group=None, broadcast=True) is False
    assert rc.read_unconfirmed and int(header_seen[-1][1]) == rc_mod.FLAG_UNREAD
    glue._apply_lr(rc.active(110), 110)
    assert calls == []
    # the next poll step reads the document and applies it
    broken["on"] = False
    assert sync_across_ranks(rc, 120, rank=0, world_size=8, device=torch.device("cpu"), group=None, broadcast=True) is True
    assert not rc.read_unconfirmed and int(header_seen[-1][1]) == rc_mod.FLAG_PAYLOAD
    glue._apply_lr(rc.active(120), 120)
    assert calls and calls[-1]["multiplier"] == 0.5


def _glue_for(rc, calls):
    """A RuntimeControlsTrainer-like object exposing `_apply_lr` over `rc` with an lr sink that records specs."""
    from mesh.runtime import runtime_controls_trainer as rct

    glue = rct.TrainerControls.__new__(rct.TrainerControls)
    glue.controls = rc
    glue.rank = 0
    glue.lr_sink = calls.append
    glue._lr_applied = None
    glue._lr_unconfirmed_logged = False
    glue.lr_multiplier = 1.0
    glue.expert_lr_multiplier = 1.0
    glue.lr_shape_active = False
    glue._safe_log = lambda msg: rc._safe_log(msg)
    return glue


def test_force_next_sync_polls_at_a_non_multiple_step(tmp_path, monkeypatch):
    import torch.distributed as dist_mod

    file = tmp_path / "runtime_controls.json"
    lines = []
    rc = RuntimeControls(file, rank=0, log=lines.append, poll_every=10, clock=lambda: ISSUED_EPOCH)
    for name in ("broadcast", "all_reduce", "ReduceOp"):
        monkeypatch.setattr(dist_mod, name, getattr(_FakeDist, name), raising=False)
    assert sync_across_ranks(rc, 100, rank=0, world_size=8, device=torch.device("cpu"), group=None, broadcast=True) is False
    # a document accepted by a step-less poll (inside a governor hold) ...
    _write(file, _doc(4, {"lr": {"multiplier": 0.7}}))
    assert rc.safe_poll(None) is True and rc._broadcast_due
    # ... would otherwise wait for step 110; the hold release forces the next loop-top sync
    rc.force_next_sync()
    assert sync_across_ranks(rc, 101, rank=0, world_size=8, device=torch.device("cpu"), group=None, broadcast=True) is True
    assert rc._broadcast_due is False and rc._force_sync_once is False
    assert sync_across_ranks(rc, 102, rank=0, world_size=8, device=torch.device("cpu"), group=None, broadcast=True) is False


# --------------------------------------------------------------------------
# ``density`` entry (2026-09-16): the live trunk sync density
# --------------------------------------------------------------------------


def test_parse_density_entry_range_and_unknown_keys():
    from mesh.runtime.runtime_controls import TrunkDensityControl, parse_entry

    entry = parse_entry("density", {"rda": 0.25, "ttl_s": 60})
    assert isinstance(entry, TrunkDensityControl) and entry.rda == 0.25 and entry.avg is None
    assert entry.ttl_s == 60.0 and entry.overrides
    assert parse_entry("density", {"rda": 1.0, "avg": 0.125}).avg == 0.125
    for bad in ({"rda": 0}, {"rda": -0.1}, {"rda": 1.01}, {"rda": "0.25"}, {"rda": float("nan")},
                {"avg": 0.5}, {}, {"rda": 0.25, "avg": 0}, {"rda": 0.25, "density": 0.5}):
        with pytest.raises(rc_mod.ControlsError):
            parse_entry("density", bad)
    doc = rc_mod.parse_controls_text(rc_mod.render_controls(_doc(3, {"density": {"rda": 0.25}})))
    assert doc.entries["density"].rda == 0.25


def test_trainer_density_request_reaches_the_sink_once_per_change_and_clears(tmp_path):
    lines = _Log()
    file = tmp_path / "runtime_controls.json"
    now = {"t": ISSUED_EPOCH + 1.0}
    clock = lambda: now["t"]  # noqa: E731
    rc = RuntimeControls(file, rank=0, log=lines, poll_every=1, clock=clock)
    sched = SaveSchedule(1536, tmp_path / "save_schedule.json", rank=0, log=lines, poll_every=1)
    specs = []
    tc = TrainerControls(
        rc, save_schedule=sched, args=SimpleNamespace(log_every=10), rank=0, world_size=1,
        device=torch.device("cpu"), broadcast=False, log=lines, quiesce_clock=_Quiesce(), own_node=0,
        owner_nodes=3, clock=clock, sleep_fn=lambda s: now.__setitem__("t", now["t"] + s),
        density_sink=specs.append,
    )
    # no entry, nothing ever installed: the sealed schedule, the sink is NOT called
    tc.step_top(1)
    assert specs == [] and tc.density_rda is None
    m = tc.step_metrics(1)
    assert m["runtime_controls.density"] == 0.0 and m["runtime_controls.density_override"] == 0.0
    _write(file, _doc(1, {"density": {"rda": 0.25}}))
    out = tc.step_top(2)
    assert out["active"] == ["density"] and tc.density_rda == 0.25 and tc.density_avg is None
    assert specs == [{"sequence": 1, "rda": 0.25, "avg": None}]
    assert any(line.startswith("runtime_controls_density step=2 sequence=1 density=0.25") for line in lines)
    assert tc.step_metrics(2)["runtime_controls.density"] == 0.25
    # unchanged document: no repeated sink call
    tc.step_top(3)
    assert len(specs) == 1
    # a newer document with an avg is a new request (sequence carried)
    _write(file, _doc(2, {"density": {"rda": 0.25, "avg": 0.125, "expires_step": 5}}))
    tc.step_top(4)
    assert specs[-1] == {"sequence": 2, "rda": 0.25, "avg": 0.125} and len(specs) == 2
    # expiry by step: None reaches the sink once (sealed schedule at the next boundary)
    tc.step_top(6)
    assert specs[-1] is None and len(specs) == 3 and tc.density_rda is None
    assert any("runtime_controls_density step=6" in line and "entry cleared" in line for line in lines)
    tc.step_top(7)
    assert len(specs) == 3
    # a sink failure is logged and never raises
    tc.density_sink = lambda spec: (_ for _ in ()).throw(ValueError("boom"))
    _write(file, _doc(3, {"density": {"rda": 0.5}}))
    tc.step_top(8)
    assert any(line.startswith("runtime_controls_density_FAILED") for line in lines)



# --------------------------------------------------------------------------
# merged documents (push_runtime_controls set/clear --entry, 2026-09-16): a
# sequence bump that leaves an entry unchanged is NOT a change of that entry
# --------------------------------------------------------------------------


def _trainer_with_sinks(tmp_path, *, rank=0):
    lines = _Log()
    file = tmp_path / "runtime_controls.json"
    now = {"t": ISSUED_EPOCH + 1.0}
    clock = lambda: now["t"]  # noqa: E731
    rc = RuntimeControls(file, rank=rank, log=lines, poll_every=1, clock=clock)
    sched = SaveSchedule(1536, tmp_path / "save_schedule.json", rank=rank, log=lines, poll_every=1)
    lr_calls, density_calls = [], []
    tc = TrainerControls(
        rc, save_schedule=sched, args=SimpleNamespace(log_every=10), rank=rank, world_size=1,
        device=torch.device("cpu"), broadcast=False, log=lines, quiesce_clock=_Quiesce(), own_node=0,
        owner_nodes=3, clock=clock, sleep_fn=lambda s: now.__setitem__("t", now["t"] + s),
        lr_sink=lambda spec: lr_calls.append(spec["multiplier"]), density_sink=density_calls.append,
    )
    return tc, file, lines, lr_calls, density_calls


def test_merged_resequence_updates_lr_echo_sequence_without_reapplying_density(tmp_path):
    tc, file, lines, lr_calls, density_calls = _trainer_with_sinks(tmp_path)
    tc.step_top(1)
    assert lr_calls == [] and density_calls == []
    # the first cut
    _write(file, _doc(1, {"lr": {"multiplier": 0.7, "expires_step": 400000}}))
    tc.step_top(2)
    assert lr_calls == [0.7] and density_calls == []
    # a density push MERGED over the live lr entry: sequence 2, lr bytes unchanged
    _write(file, _doc(2, {"lr": {"multiplier": 0.7, "expires_step": 400000}, "density": {"rda": 0.125}}))
    out = tc.step_top(3)
    assert out["changed"] and out["active"] == ["density", "lr"]
    assert lr_calls == [0.7, 0.7]  # unchanged m carries the new document sequence
    assert density_calls == [{"sequence": 2, "rda": 0.125, "avg": None}]
    assert sum(1 for line in lines if line.startswith("runtime_controls_lr ")) == 2   # steps 2 and 3 (0.7)
    # an lr push MERGED over the live density entry: sequence 3, density bytes unchanged
    _write(file, _doc(3, {"lr": {"multiplier": 0.49, "expires_step": 400000}, "density": {"rda": 0.125}}))
    tc.step_top(4)
    assert lr_calls == [0.7, 0.7, 0.49]
    assert len(density_calls) == 1                                       # density NOT re-handed to the latch
    assert sum(1 for line in lines if line.startswith("runtime_controls_density ")) == 1
    assert tc.step_metrics(4)["runtime_controls.sequence"] == 3.0 and tc.density_rda == 0.125
    # a merged re-push that changes NEITHER (e.g. a governor entry added): only the LR echo sequence updates
    _write(file, _doc(4, {"lr": {"multiplier": 0.49, "expires_step": 400000}, "density": {"rda": 0.125},
                          "log": {"log_every": 1}}))
    tc.step_top(5)
    assert lr_calls == [0.7, 0.7, 0.49, 0.49] and len(density_calls) == 1
    # clear --entry density (merged, sequence 5): density cleared once, lr untouched
    _write(file, _doc(5, {"lr": {"multiplier": 0.49, "expires_step": 400000}, "log": {"log_every": 1}}))
    tc.step_top(6)
    assert density_calls[-1] is None and len(density_calls) == 2 and lr_calls == [0.7, 0.7, 0.49, 0.49, 0.49]
    # the same density value re-pushed after the clear IS a change again (value keying, not sequence keying)
    _write(file, _doc(6, {"lr": {"multiplier": 0.49, "expires_step": 400000}, "density": {"rda": 0.125}}))
    tc.step_top(7)
    assert density_calls[-1] == {"sequence": 6, "rda": 0.125, "avg": None} and len(density_calls) == 3


def test_merged_resequence_never_recommits_the_same_density_at_a_boundary():
    """The trainer's boundary latch compares policies by VALUE: a merged
    document that re-sequences an unchanged density entry commits nothing."""
    from mesh.runtime.trunk_syncer.density import RuntimeDensityLatch

    latch = RuntimeDensityLatch()
    latch.offer({"sequence": 1, "rda": 0.125, "avg": None})
    assert latch.at_step(boundary=True) == {"sequence": 1, "rda": 0.125, "avg": None}
    latch.offer({"sequence": 2, "rda": 0.125, "avg": None})            # merged re-push, same value
    assert not latch.request_dirty
    assert latch.at_step(boundary=True) is None and latch.density(0.25) == 0.125
    latch.offer({"sequence": 3, "rda": 0.25, "avg": None})              # a real change commits
    assert latch.at_step(boundary=True) == {"sequence": 3, "rda": 0.25, "avg": None}


def test_a_restarted_or_joining_box_installs_both_entries_of_a_merged_document(tmp_path):
    _write(tmp_path / "runtime_controls.json",
           _doc(7, {"lr": {"multiplier": 0.49, "expires_step": 400000}, "density": {"rda": 0.125, "avg": 0.0625}}))
    tc, file, lines, lr_calls, density_calls = _trainer_with_sinks(tmp_path)
    out = tc.step_top(120000)                                            # first poll of a fresh process, mid-run
    assert out["changed"] and out["active"] == ["density", "lr"]
    assert lr_calls == [0.49] and tc.lr_multiplier == 0.49               # straight to the live value, never 1.0 first
    assert density_calls == [{"sequence": 7, "rda": 0.125, "avg": 0.0625}] and tc.density_rda == 0.125
    assert tc.step_metrics(120000)["runtime_controls.sequence"] == 7.0
    # the next step is quiet
    tc.step_top(120001)
    assert lr_calls == [0.49] and len(density_calls) == 1


def test_governor_freeze_reports_active_document_and_expires_local_pacing(tmp_path):
    wiring = SimpleNamespace(source=SimpleNamespace(target_multiplier=1.0), freeze=None)
    tc, rc, sched, args, quiesce, lines, file, now = _trainer(tmp_path, accum_align=wiring)
    _write(file, _doc(1, {"governor": {"accum_freeze": 20, "expires_step": 10}}))
    active = tc.step_top(2)
    assert active["accum_freeze"] == wiring.freeze == 20
    # The reported control remains independent of phase/local aligner pins.
    wiring.freeze = 7
    assert tc.step_top(3)["accum_freeze"] == 20
    assert tc.step_top(11)["accum_freeze"] is None
    assert wiring.freeze is None


def test_parse_owner_step_every_entry_range_and_unknown_keys():
    """r37 A6: the expert-lane lap cadence entry (1..OWNER_STEP_EVERY_MAX, `every` required)."""
    from mesh.runtime.runtime_controls import (
        ENTRY_OWNER_STEP_EVERY, ENTRY_TYPES, OWNER_STEP_EVERY_MAX, OwnerStepEveryControl, parse_entry,
    )

    assert ENTRY_TYPES[ENTRY_OWNER_STEP_EVERY] is OwnerStepEveryControl
    entry = parse_entry("owner_step_every", {"every": 4, "ttl_s": 60})
    assert isinstance(entry, OwnerStepEveryControl) and entry.every == 4 and entry.ttl_s == 60.0
    assert parse_entry("owner_step_every", {"every": 1}).every == 1
    assert parse_entry("owner_step_every", {"every": OWNER_STEP_EVERY_MAX, "expires_step": 10}).expires_step == 10
    for bad in ({}, {"every": 0}, {"every": OWNER_STEP_EVERY_MAX + 1}, {"every": 2.5}, {"every": "4"},
                {"every": True}, {"every": 4, "ratio": 1.0}, {"k": 4}):
        with pytest.raises(rc_mod.ControlsError):
            parse_entry("owner_step_every", bad)
    doc = rc_mod.parse_controls_text(rc_mod.render_controls(_doc(3, {"owner_step_every": {"every": 8}})))
    assert doc.entries["owner_step_every"].every == 8


def test_trainer_owner_step_every_reaches_the_sink_like_adapter_lr(tmp_path):
    """The active entry's value (or None once cleared/expired) is handed to the
    optimizer sink on every step_top -- the optimizer, not the applier, decides
    WHEN it lands (its next window boundary)."""
    lines = _Log()
    file = tmp_path / "runtime_controls.json"
    now = {"t": ISSUED_EPOCH + 1.0}
    clock = lambda: now["t"]  # noqa: E731
    rc = RuntimeControls(file, rank=0, log=lines, poll_every=1, clock=clock)
    sched = SaveSchedule(1536, tmp_path / "save_schedule.json", rank=0, log=lines, poll_every=1)
    cadence_calls, ratio_calls = [], []
    tc = TrainerControls(
        rc, save_schedule=sched, args=SimpleNamespace(log_every=10), rank=0, world_size=1,
        device=torch.device("cpu"), broadcast=False, log=lines, quiesce_clock=_Quiesce(), own_node=0,
        owner_nodes=3, clock=clock, sleep_fn=lambda s: now.__setitem__("t", now["t"] + s),
        adapter_lr_sink=ratio_calls.append, owner_step_every_sink=cadence_calls.append,
    )
    tc.step_top(1)
    assert cadence_calls == [None] and ratio_calls == [None]
    _write(file, _doc(1, {"owner_step_every": {"every": 4}, "adapter_lr": {"ratio": 0.5}}))
    out = tc.step_top(2)
    assert sorted(out["active"]) == ["adapter_lr", "owner_step_every"]
    assert cadence_calls == [None, 4] and ratio_calls == [None, 0.5]
    tc.step_top(3)                                     # unchanged document: handed over again, same value
    assert cadence_calls == [None, 4, 4]
    _write(file, _doc(2, {"owner_step_every": {"every": 2, "expires_step": 5}}))
    tc.step_top(4)
    assert cadence_calls[-1] == 2 and ratio_calls[-1] is None
    tc.step_top(6)                                     # expired by step: the sealed value
    assert cadence_calls[-1] is None
    file.unlink()
    tc.step_top(7)
    assert cadence_calls[-1] is None and len(cadence_calls) == 6
