"""The slot worker's one-contributor-at-a-time merge gives the kit's merge, bit for bit.

The kit's merge function is called directly on a coordinator built the way
the slot worker builds it; the streaming merge is called on the same inputs.
Then two real slot workers, one with each merge, fold the same evidence.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from mesh.runtime import expert_owner_host as EOH
from mesh.runtime import expert_owner_host_merge as SM
from mesh.runtime import expert_owner_hosts as OH
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config
from tests.runtime.test_expert_owner_host_check import _Owner


def _bits(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().view(np.uint32)


def _inputs(n: int, out_f: int, in_f: int, rank: int, seed: int, *, anchors: bool, outlier: bool):
    g = torch.Generator().manual_seed(seed)
    parts, anchor = [], []
    for (o, i) in ((out_f, in_f), (in_f, out_f)):          # up, down
        a = (torch.randn((n, rank, i), generator=g) * 0.7).to(torch.bfloat16)
        b = (torch.randn((n, o, rank), generator=g) * 0.7).to(torch.bfloat16)
        if outlier and n >= 4:
            b[1] = (b[1].float() * 16.0).to(torch.bfloat16)    # far above three times the median: clipped
        parts += [a, b]
        anchor += [(torch.randn((n, rank, i), generator=g) * 0.7).to(torch.bfloat16),
                   (torch.randn((n, o, rank), generator=g) * 0.7).to(torch.bfloat16)]
    w = torch.rand(n, generator=g) + 0.1
    return tuple(parts), (tuple(anchor) if anchors else None), (w / w.sum()).to(torch.float32)


@pytest.mark.parametrize("chunk", [32, 16, 8])
def test_streaming_merge_equals_the_kit_merge_bit_for_bit(monkeypatch, chunk):
    owner = _Owner(monkeypatch)
    try:
        co = owner.bridge.coordinator
        kit = co._merge_dense_clients_chunked
        cases = 0
        for n in (1, 2, 3, 4, 5, 15, 16, 17, 18, 22, 31, 32, 33, 40, 48, 49, 64, 70):
            for anchors in (False, True):
                for outlier in (False, True):
                    fp, ap, w = _inputs(n, 64, 32, 4, 1000 * n + 10 * anchors + outlier, anchors=anchors, outlier=outlier)
                    kw = dict(chunk=chunk, stats={}, collect_diagnostics=False, clip_multiplicity=None,
                              clip_multiplier=None, owner_dense=None)
                    clip_a: list = []
                    clip_b: list = []
                    want, _ = kit(owner.runtime, fp, ap, w, clip_scales_out=clip_a, **kw)
                    got, _ = SM.streaming_merge(co, kit, owner.runtime, fp, ap, w, clip_scales_out=clip_b, **kw)
                    for p, (x, y) in enumerate(zip(want, got, strict=True)):
                        diff = int((_bits(x) != _bits(y)).sum())
                        # Only the sign of a zero may differ before the master is touched; there is none here.
                        assert diff == 0, f"n={n} chunk={chunk} anchors={anchors} outlier={outlier} projection {p}: {diff} values differ"
                    assert len(clip_a) == len(clip_b)
                    for x, y in zip(clip_a, clip_b, strict=True):
                        assert (x is None) == (y is None)
                        if x is not None:
                            assert np.array_equal(_bits(x), _bits(y))
                            if outlier and n >= 4:
                                assert float(x.min()) < 1.0      # the clip really acted
                    cases += 1
        assert cases == 72
    finally:
        owner.controller.close()


def test_the_kit_merge_with_chunks_of_16_equals_chunks_of_32_up_to_32_contributors(monkeypatch):
    """Why a slot may expand 16 contributors at a time instead of 32 without changing a bit:
    the sealed profile folds at most 32 contributors, and the library adds them in blocks of 16."""
    owner = _Owner(monkeypatch)
    try:
        kit = owner.bridge.coordinator._merge_dense_clients_chunked
        for n in (1, 5, 16, 17, 18, 22, 31, 32):
            fp, ap, w = _inputs(n, 64, 32, 4, 77 + n, anchors=True, outlier=True)
            kw = dict(stats={}, collect_diagnostics=False, clip_multiplicity=None, clip_multiplier=None, owner_dense=None)
            a, _ = kit(owner.runtime, fp, ap, w, chunk=32, **kw)
            b, _ = kit(owner.runtime, fp, ap, w, chunk=16, **kw)
            for x, y in zip(a, b, strict=True):
                assert np.array_equal(_bits(x), _bits(y)), n
    finally:
        owner.controller.close()


SLOTS, SLOT, WIRE_EXPERT = 2, 1, 5


def _worker(tmp_path: Path, monkeypatch, *, merge: str) -> EOH.SlotWorker:
    cfg = scale_1k_expert_lane_config(sample_k=0, owner_host_slots=SLOTS, poll_auth=True, reanchor_lag=3)
    cfg["env"]["MESH_EVL_OWNER_HOST_QUORUM"] = "18"
    ro = {"run_id": "cd" * 16, "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "adapter_rank": 8},
          "legacy_trunk_home": {"relays": ["127.0.0.1:1"], "expert_lane_config": cfg}}
    monkeypatch.setattr(OH, "_load_run_object", lambda _p, **_kw: ro)
    w = EOH.SlotWorker(argparse.Namespace(
        slot=SLOT, term=1, state_dir=str(tmp_path / merge / "state"), work_dir=str(tmp_path / merge / "work"),
        run_object="unused", etcd="127.0.0.1:1", relay="127.0.0.1:1", relay_region="r0",
        host_key_dir=str(tmp_path / merge / "key"), threads=1, status_period_s=2.0, replay_fold_timeout_s=30.0,
        checkpoint_every_folds=0, checkpoint_every_s=0.0, journal_history="keep", merge=merge,
    ))
    w.build()
    w.replay_journal()
    w.journal.open_for_append()
    return w


def test_two_slot_workers_one_with_each_merge_make_the_same_versions(tmp_path: Path, monkeypatch):
    a = _worker(tmp_path, monkeypatch, merge="kit")
    b = _worker(tmp_path, monkeypatch, merge="stream")
    try:
        assert hasattr(b.bridge.coordinator, "_streaming_merge_original")
        assert not hasattr(a.bridge.coordinator, "_streaming_merge_original")
        width = 2 * a.shape["rank"] * (a.shape["inter"] + a.shape["d_in"])
        for version in range(4):
            st = a._state(0, WIRE_EXPERT)
            assert st.checksum == b._state(0, WIRE_EXPERT).checksum
            for n in range(22):                           # more than one block of 16
                common = torch.Generator().manual_seed(500 + version)
                own = torch.Generator().manual_seed(n * 31 + version)
                scale = 14.0 if n == 3 else 1.0           # one contributor far outside the cohort: clipped
                vec = ((torch.randn(width, generator=common) * 0.8 + torch.randn(width, generator=own) * 0.2) * scale).to(torch.bfloat16)
                art = encode_federated_head_evidence(
                    vec, run_id=a.run_id, membership_epoch=0, key=ExpertStateKey(0, WIRE_EXPERT), composer_id=20_000 + n,
                    base_version=version, base_checksum=st.checksum, snapshot_sequence=version + 1, source_step=version + 1,
                    assignment_count=100 + n, total_assignment_count=100 + n, codec=a.policy.evidence_codec,
                    semantics=a.policy.evidence_semantics, adapter_scaling="rslora",
                ).artifact
                for w in (a, b):
                    assert "admitted" in str(EOH._ControllerView(w).receive_evidence(20_000 + n, art)).lower()
            for w in (a, b):
                w.step += 1
                seen, bumped, dl = len(w.folds), time.monotonic(), time.monotonic() + 30
                while time.monotonic() < dl and int(w._state(0, WIRE_EXPERT, checksum=False).base_version) <= version:
                    if len(w.folds) > seen or time.monotonic() - bumped >= 0.3:
                        seen, bumped = len(w.folds), time.monotonic()
                        w.step += 1
                    w._drive()
                    time.sleep(0.005)
                assert int(w._state(0, WIRE_EXPERT).base_version) == version + 1
                assert len(w.folds[-1]["contributors"]) == 22
        sa, sb = a._state(0, WIRE_EXPERT), b._state(0, WIRE_EXPERT)
        assert sa.checksum == sb.checksum and torch.equal(sa.codes, sb.codes)
        j = (WIRE_EXPERT - SLOT) // SLOTS
        for name in ("masters_up", "masters_dn"):
            x, y = getattr(a.runtimes[0].state, name)[j], getattr(b.runtimes[0].state, name)[j]
            assert np.array_equal(_bits(x), _bits(y)), name
    finally:
        for w in (a, b):
            w.controller.close()
            w.journal.close()


def test_a_slot_worker_started_without_a_merge_choice_uses_the_streaming_merge(tmp_path: Path, monkeypatch):
    """The one-contributor-at-a-time merge is the slot worker's default: an operator who starts an
    owner host without ``--merge`` gets it (the same bits, less memory, less processor time)."""
    import subprocess
    import sys

    assert EOH.DEFAULT_MERGE == "stream"
    out = subprocess.run([sys.executable, "-m", "mesh.runtime.expert_owner_host", "host", "--help"],
                         capture_output=True, text=True, timeout=120).stdout
    assert "stream (the default)" in " ".join(out.split())
    w = _worker(tmp_path, monkeypatch, merge="stream")
    del w.args.merge                                   # as a caller that never heard of the option
    w2 = EOH.SlotWorker(w.args)
    w2.build()
    assert hasattr(w2.bridge.coordinator, "_streaming_merge_original")


def test_a_sealed_fold_thread_count_wins_over_the_command_line(tmp_path: Path, monkeypatch):
    """The kit's scale update depends on the fold thread count, so every holder of a slot must
    use one count: the sealed one, whatever a host was started with."""
    import torch

    before = torch.get_num_threads()
    try:
        cfg = scale_1k_expert_lane_config(sample_k=0, owner_host_slots=SLOTS, poll_auth=True, reanchor_lag=3)
        cfg["env"]["MESH_EVL_OWNER_HOST_QUORUM"] = "18"
        cfg["env"][EOH.SEALED_FOLD_THREADS] = "2"
        ro = {"run_id": "cd" * 16, "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "adapter_rank": 8},
              "legacy_trunk_home": {"relays": ["127.0.0.1:1"], "expert_lane_config": cfg}}
        monkeypatch.setattr(OH, "_load_run_object", lambda _p, **_kw: ro)
        w = EOH.SlotWorker(argparse.Namespace(
            slot=SLOT, term=1, state_dir=str(tmp_path / "state"), work_dir=str(tmp_path / "work"),
            run_object="unused", etcd="127.0.0.1:1", relay="127.0.0.1:1", relay_region="r0",
            host_key_dir=str(tmp_path / "key"), threads=1, status_period_s=2.0, replay_fold_timeout_s=30.0,
            checkpoint_every_folds=0, checkpoint_every_s=0.0, journal_history="keep", merge="stream",
        ))
        w.build()
        assert w.fold_threads == 2 and torch.get_num_threads() == 2
        # nothing sealed: the command line's count, as before
        w2 = _worker(tmp_path, monkeypatch, merge="kit")
        assert w2.fold_threads == 1 and torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)


def test_slot_workers_get_the_allocator_settings_on_linux_unless_the_operator_set_them():
    env = EOH.slot_worker_env({"A": "1"}, platform="linux")
    assert env["A"] == "1" and env["GLIBC_TUNABLES"] == EOH.SLOT_WORKER_ALLOCATOR
    assert "mmap_threshold" in EOH.SLOT_WORKER_ALLOCATOR and "trim_threshold" in EOH.SLOT_WORKER_ALLOCATOR
    assert "GLIBC_TUNABLES" not in EOH.slot_worker_env({"A": "1"}, platform="darwin")
    assert "GLIBC_TUNABLES" not in EOH.slot_worker_env({"A": "1"}, allocator="default", platform="linux")
    assert EOH.slot_worker_env({"GLIBC_TUNABLES": "x=1"}, platform="linux")["GLIBC_TUNABLES"] == "x=1"
