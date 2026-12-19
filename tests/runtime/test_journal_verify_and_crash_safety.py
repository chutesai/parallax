"""Failing-first tests for Deliverable 1: journal_verify vs journal_fsync,
inline single-sync bit verification, batched/parallel live_digest, and
SIGKILL crash safety between swap_installs (apply) and journal append."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from mesh.control import trunk_authority as ta
from mesh.runtime import trunk_client as tc
from mesh.runtime.canonical_root import fragment_state_digest, tensor_digest
from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig
from mesh.runtime.legacy_trunk_binding import SparkLegacyTrunkAdapter
from mesh.runtime.step_phase_timer import PHASE_NAMES, StepPhaseTimer
from mesh.runtime.trunk_syncer import learner as L


def _make_adapter(
    tmp_path: Path,
    *,
    n_fragments: int = 4,
    dim: int = 32,
    live_digest_compare: bool = True,
    install_foreach: bool = True,
):
    torch.manual_seed(7)
    model = torch.nn.Sequential(
        *(torch.nn.Linear(dim, dim, bias=False) for _ in range(n_fragments))
    ).to(torch.bfloat16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    bindings = SimpleNamespace(
        model=model,
        device="cpu",
        optimized_recipe=False,
        state_objects={"model": model, "trunk_optimizer": SimpleNamespace(optimizer=opt)},
        optimizer_step=lambda step, toks: None,
    )
    native = SimpleNamespace(
        backend=SimpleNamespace(
            bindings=bindings,
            require_optimizer_boundary=lambda: None,
        )
    )

    class _DummyTransport:
        def start(self):
            pass

        def stop(self):
            pass

        def poll_records(self, *a, **k):
            return []

    cfg = L.LearnerConfig(
        H=max(2, n_fragments),
        tau=1,
        fold_on_install=True,
        anchor_windows=True,
        install_foreach=install_foreach,
        fold_threads=0,
        state_device="cpu",
        csrda=CoupledSparseRDAConfig(),
        require_adapter=False,
    )
    journal_path = tmp_path / "trunk_install_journal.jsonl"
    return (
        SparkLegacyTrunkAdapter(
            native,
            node_id=1,
            incarnation=1,
            is_owner=True,
            cfg=cfg,
            transport=_DummyTransport(),
            n_fragments=n_fragments,
            run_id="0" * 32,
            router_family=False,
            dense_sensitive_sync=False,
            install_journal_path=journal_path,
            live_digest_compare=live_digest_compare,
        ),
        journal_path,
    )


def test_lambda_profile_policy_keeps_live_digest_compare_off_by_default():
    # The independent per-step hash of installed fragments stays the default; the on-device compare is opt-in.
    policy = ta.lambda_profile_policy(run_id="a" * 32, relays=["127.0.0.1:9000"])
    assert "live_digest_compare" not in policy
    assert policy.get("install_foreach") is False
    validated = ta.validate(
        {"trunk_authority": ta.LEGACY_HOME, "legacy_trunk_home": policy}
    )
    assert validated.get("live_digest_compare") in (None, False)


def test_swap_installs_inline_verify_avoids_extra_stage_copy_and_catches_corruption(
    tmp_path: Path,
):
    adapter, journal_path = _make_adapter(
        tmp_path, n_fragments=4, dim=32, live_digest_compare=True, install_foreach=True
    )
    try:
        expected = {}
        for fid in range(4):
            slot = adapter.learner._slots[fid]
            pub_next = (torch.randn(slot.layout.numel) * 0.1).to(torch.bfloat16)
            dig = slot.layout.digest(pub_next)
            expected[fid] = dig
            with slot.lock:
                slot.window_base = {
                    v.key: v.select(adapter.learner._aliases[0][v.name]).detach().clone()
                    for v in slot.layout.views
                }
                slot.ready = L._Ready(
                    pub_next=pub_next,
                    version=1,
                    digest=dig,
                    kind=L.INSTALL_UPDATE,
                    ready_at=time.monotonic(),
                )

        with mock.patch.object(
            adapter,
            "live_digest",
            side_effect=AssertionError("must not fall back to full live_digest on clean install"),
        ), mock.patch.object(
            adapter,
            "_bits_equal",
            side_effect=AssertionError("inline swap_installs verification must skip second per-view compare in _record_install_journal"),
        ):
            installed = adapter.swap_ready_installs(step=1)

        assert len(installed) == 4
        # One-shot inline verification tokens must be consumed by _record_install_journal
        # so a subsequent corruption + direct _verified_live_digest call catches it.
        assert hasattr(adapter.learner, "_last_swap_verified_digests")
        assert not adapter.learner._last_swap_verified_digests

        lines = [json.loads(l) for l in journal_path.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 4
        for row in lines:
            assert row["live_digest"] == expected[row["fragment_id"]]
            assert row["digest"] == expected[row["fragment_id"]]

        # Corrupt one live bit -> direct _verified_live_digest must refuse & recompute
        slot0 = adapter.learner._slots[0]
        v0 = slot0.layout.views[0]
        with torch.no_grad():
            v0.select(adapter.params[v0.name]).view(torch.int16).reshape(-1)[0] ^= 1
        got = adapter._verified_live_digest(0, expected[0])
        assert got != expected[0]
        assert got == adapter.live_digest(0)
    finally:
        adapter.stop()


def test_journal_fsync_timer_batches_one_fsync_and_splits_journal_verify(tmp_path: Path):
    assert "journal_verify" in PHASE_NAMES
    assert "journal_fsync" in PHASE_NAMES

    adapter, journal_path = _make_adapter(
        tmp_path, n_fragments=6, dim=16, live_digest_compare=True, install_foreach=True
    )
    try:
        for fid in range(6):
            slot = adapter.learner._slots[fid]
            pub_next = (torch.randn(slot.layout.numel) * 0.1).to(torch.bfloat16)
            with slot.lock:
                slot.ready = L._Ready(
                    pub_next=pub_next,
                    version=1,
                    digest=slot.layout.digest(pub_next),
                    kind=L.INSTALL_NOOP,
                    ready_at=time.monotonic(),
                )

        fsync_calls = []
        orig_fsync = os.fsync

        def spy_fsync(fd):
            fsync_calls.append(fd)
            return orig_fsync(fd)

        timer = StepPhaseTimer(cuda=False)
        timer.begin_step()
        with mock.patch("os.fsync", side_effect=spy_fsync):
            installed = adapter.swap_ready_installs(step=2, phase_timer=timer)
        step_s, phase_s = timer.finish_step()

        assert len(installed) == 6
        assert len(fsync_calls) == 1, f"expected 1 batched fsync for 6 fragments, got {len(fsync_calls)}"
        assert phase_s["journal_verify"] >= 0.0
        assert phase_s["journal_fsync"] > 0.0
        assert abs(sum(phase_s.values()) - step_s) < 1e-6
    finally:
        adapter.stop()


def test_independent_live_digest_parallel_matches_serial_bit_exact(tmp_path: Path):
    # > 4 MiB total across 4 tensors exercises parallel blake2b path in fragment_digest_of
    torch.manual_seed(11)
    tensors = {
        f"layer.{i}.weight": torch.randn(512, 1024, dtype=torch.bfloat16)
        for i in range(4)
    }
    serial_entries = [
        (name, tensor_digest(tc._tensor_byte_view(t), dtype=str(t.dtype), shape=tuple(t.shape)))
        for name, t in tensors.items()
    ]
    expected = fragment_state_digest(serial_entries)
    assert tc.fragment_digest_of(tensors) == expected


_SIGKILL_CHILD_SCRIPT = r"""
import json, os, signal, sys, time
from pathlib import Path
from types import SimpleNamespace
import torch
from mesh.runtime.coupled_sparse_rda import CoupledSparseRDAConfig
from mesh.runtime.legacy_trunk_binding import SparkLegacyTrunkAdapter
from mesh.runtime.trunk_syncer import learner as L

mode = sys.argv[1]  # "control" | "victim_crash" | "victim_restart"
work = Path(sys.argv[2])

torch.manual_seed(1234)
model = torch.nn.Sequential(
    torch.nn.Linear(32, 32, bias=False),
    torch.nn.Linear(32, 32, bias=False),
).to(torch.bfloat16)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
bindings = SimpleNamespace(
    model=model, device="cpu", optimized_recipe=False,
    state_objects={"model": model, "trunk_optimizer": SimpleNamespace(optimizer=opt)},
    optimizer_step=lambda step, toks: None,
)
native = SimpleNamespace(
    backend=SimpleNamespace(bindings=bindings, require_optimizer_boundary=lambda: None)
)

class _DummyTransport:
    def start(self): pass
    def stop(self): pass
    def poll_records(self, *a, **k): return []

cfg = L.LearnerConfig(
    H=2, tau=1, fold_on_install=True, anchor_windows=True,
    install_foreach=True, fold_threads=0, state_device="cpu",
    csrda=CoupledSparseRDAConfig(), require_adapter=False,
)
journal_path = work / f"{mode.split('_')[0]}_journal.jsonl"
ckpt_path = work / f"{mode.split('_')[0]}_trunk_state.pt"
adapter = SparkLegacyTrunkAdapter(
    native, node_id=1, incarnation=1, is_owner=True, cfg=cfg,
    transport=_DummyTransport(), n_fragments=2, run_id="0" * 32,
    router_family=False, dense_sensitive_sync=False,
    install_journal_path=journal_path,
    checkpoint_path=ckpt_path,
    live_digest_compare=True,
)

# Deterministic versions 1 and 2 published by the home
gen = torch.Generator().manual_seed(999)
pubs = {}
for ver in (1, 2):
    pubs[ver] = {}
    for fid in range(2):
        n = adapter.learner._slots[fid].layout.numel
        t = (torch.randn(n, generator=gen) * 0.1).to(torch.bfloat16)
        pubs[ver][fid] = (t, adapter.learner._slots[fid].layout.digest(t))

def stage_version(ver):
    for fid in range(2):
        slot = adapter.learner._slots[fid]
        t, dig = pubs[ver][fid]
        with slot.lock:
            slot.ready = L._Ready(
                pub_next=t.clone(), version=ver, digest=dig,
                kind=L.INSTALL_UPDATE, ready_at=time.monotonic(),
            )

try:
    if mode == "control":
        stage_version(1)
        adapter.swap_ready_installs(step=1)
        adapter.save_checkpoint(ckpt_path)
        stage_version(2)
        adapter.swap_ready_installs(step=2)
        out = {
            "versions": adapter.versions(),
            "pub_digests": adapter.pub_digests(),
            "live_digests": adapter.live_digests(),
        }
        (work / "control_out.json").write_text(json.dumps(out, sort_keys=True), encoding="utf-8")
    elif mode == "victim_crash":
        stage_version(1)
        adapter.swap_ready_installs(step=1)
        adapter.save_checkpoint(ckpt_path)
        stage_version(2)
        # Crash with SIGKILL strictly BETWEEN swap_installs (apply) and _record_install_journal!
        orig_journal = adapter._record_install_journal
        def kill_before_journal(step, installed, *a, **k):
            os.kill(os.getpid(), signal.SIGKILL)
        adapter._record_install_journal = kill_before_journal
        adapter.swap_ready_installs(step=2)
    elif mode == "victim_restart":
        # Restart reads ONLY trunk_learner_state.pt (never trunk_install_journal.jsonl)
        assert ckpt_path.is_file()
        adapter.load_checkpoint(ckpt_path)
        # Re-apply version 2 from trunk home (same version 2 the home already committed)
        stage_version(2)
        adapter.swap_ready_installs(step=2)
        out = {
            "versions": adapter.versions(),
            "pub_digests": adapter.pub_digests(),
            "live_digests": adapter.live_digests(),
        }
        (work / "victim_out.json").write_text(json.dumps(out, sort_keys=True), encoding="utf-8")
finally:
    adapter.stop()
"""


def test_sigkill_between_apply_and_journal_restarted_trunk_digests_match_control(tmp_path: Path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(Path.cwd()))

    # 1. Control completes v1 -> checkpoint -> v2
    r_ctrl = subprocess.run(
        [sys.executable, "-c", _SIGKILL_CHILD_SCRIPT, "control", str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_ctrl.returncode == 0, r_ctrl.stderr

    # 2. Victim completes v1 -> checkpoint -> applies v2 -> SIGKILL before journal write
    r_crash = subprocess.run(
        [sys.executable, "-c", _SIGKILL_CHILD_SCRIPT, "victim_crash", str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_crash.returncode == -signal.SIGKILL, (
        f"expected SIGKILL (-9), got {r_crash.returncode}: {r_crash.stderr}"
    )
    victim_journal_lines = [
        json.loads(l)
        for l in (tmp_path / "victim_journal.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(r["version"] == 1 for r in victim_journal_lines), (
        "journal must NOT contain version 2 after SIGKILL between apply and journal"
    )

    # 3. Restarted victim restores checkpoint (ignoring journal) and catches up to v2
    r_restart = subprocess.run(
        [sys.executable, "-c", _SIGKILL_CHILD_SCRIPT, "victim_restart", str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_restart.returncode == 0, r_restart.stderr

    ctrl_out = json.loads((tmp_path / "control_out.json").read_text(encoding="utf-8"))
    victim_out = json.loads((tmp_path / "victim_out.json").read_text(encoding="utf-8"))
    assert victim_out == ctrl_out, f"restarted victim diverged from control: {victim_out} != {ctrl_out}"
