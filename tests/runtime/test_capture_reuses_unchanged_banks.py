"""A checkpoint capture takes an unchanged expert bank from the last checkpoint instead of rebuilding it.

Measured on the real machines: a 52 GB launch-shape checkpoint held training for 295-414 s, of which
about 280 s is the coordinator's second encoding of the expert banks, rebuilt row by row on the
training thread (unpack to int8 on the device, copy to host, repack), although those banks do not
change between checkpoints unless an expert was installed.  Deferred sync and hard links did not
help (414 s): the time is not the disk.

With the learner-local option ``reuse_verified_expert_banks``: the bank objects are hashed first; a
runtime whose bank tree and fingerprint (row ids, base and scale versions, scale layout, carry rows)
equal those of the last authenticated checkpoint has the same rows and bindings, so its subtree is
taken from that checkpoint and its chunks are read back from local disk and checked by sha256.
The resulting manifest is byte-identical to a full capture.  Anything else is derived as before.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.backends.spark_gb10 import checkpoint as ckpt
from mesh.backends.spark_gb10.backend import BackendContext, LearnerBindings
from mesh.backends.spark_gb10.streaming import Deferred
from mesh.participant import local_options as LO
from mesh.runtime.fleet_formats import tensors as F

ROWS, WIDTH = 4, 300_000


@pytest.fixture(autouse=True)
def _reset():
    LO.reset()
    yield
    LO.reset()


def _bank_state(seed: int):
    g = torch.Generator().manual_seed(seed)
    return SimpleNamespace(
        t_up=torch.randint(-1, 2, (ROWS, WIDTH), dtype=torch.int8, generator=g),
        t_dn=torch.randint(-1, 2, (ROWS, WIDTH), dtype=torch.int8, generator=g),
        a_up=torch.rand(ROWS, generator=g) + 0.5, a_dn=torch.rand(ROWS, generator=g) + 0.5,
        t_gate=None, _packed_source_up=None, _packed_source_dn=None,
        _ternary2_cache_is_source=False, _ternary2_cache=None, has_compact_fp4_source=False)


class _Coordinator:
    def __init__(self, states):
        self.states, self.derived = states, []
        self.versions = [[0] * ROWS for _ in states]
        self.fingerprint_error = False

    def offnode_ids(self, i):
        return list(range(ROWS))

    def bank_fingerprint(self, i):
        if self.fingerprint_error:
            raise RuntimeError("unexpected layout")
        return (tuple(range(ROWS)), tuple(self.versions[i]), "carry-none")

    def _derive(self, i):
        self.derived.append(i)
        s = self.states[i]
        return dict(expert_ids=list(range(ROWS)), codes=torch.cat([s.t_up, s.t_dn], dim=1).clone(),
                    row_checksums=[f"binding-{i}-{e}-v{self.versions[i][e]}" for e in range(ROWS)])

    def checkpoint_state(self, skip_banks=()):
        skip = {str(k) for k in skip_banks}
        return dict(schema=10, offnode_code_banks={
            str(i): Deferred(lambda i=i: self._derive(i)) for i in range(len(self.states)) if str(i) not in skip})

    def state_dict(self):
        return self.checkpoint_state()

    def load_state_dict(self, row):
        raise AssertionError

    def load_checkpoint_state(self, row, bundle):
        payload = ckpt._decode(row, bundle)
        for key, bank in payload["offnode_code_banks"].items():
            s = self.states[int(key)]
            s.t_up.copy_(bank["codes"][:, :WIDTH])
            s.t_dn.copy_(bank["codes"][:, WIDTH:])


def _learner():
    torch.manual_seed(5)
    model = torch.nn.Linear(8, 8)
    states = [_bank_state(1), _bank_state(2)]
    coord = _Coordinator(states)
    optimizer = SimpleNamespace(state_dict=lambda: {"step": 3}, load_state_dict=lambda s: None)
    objects = {"model": model, "optimizer": optimizer, "coordinator": coord,
               "bank_0": ckpt.LogicalBankCheckpoint(states[0]), "bank_1": ckpt.LogicalBankCheckpoint(states[1])}
    bindings = LearnerBindings(
        model=model, state_objects=objects, restore_order=("coordinator", "bank_0", "bank_1", "model", "optimizer"),
        zero_grad=lambda: None, loss_sum=lambda *a: None, optimizer_step=lambda *a: None,
        numerics=SimpleNamespace(verify_initialization=lambda: None), refresh_execution=lambda: None, device="cpu")
    ctx = BackendContext(run_genesis_id="1" * 32, run_id="2" * 32, lineage_id="3" * 32,
                         recipe_digest=b"\x04" * 32, execution_profile="cpu")
    return SimpleNamespace(model=model, states=states, coord=coord, bindings=bindings, ctx=ctx, objects=objects)


def _save(L, directory, steps):
    L.coord.derived.clear()
    return ckpt.save(L.bindings, context=L.ctx, directory=directory, steps=steps, tokens=steps * 10, elapsed_ns=1)


def _enable(tmp_path):
    LO.write(tmp_path, {"reuse_verified_expert_banks": True})
    LO.install(tmp_path)


def _train_a_step(L):
    with torch.no_grad():
        L.model.weight.add_(0.01)


def test_default_rebuilds_every_bank_at_every_capture(tmp_path: Path, capsys):
    L = _learner()
    _save(L, tmp_path / "c1", 1)
    _train_a_step(L)
    _save(L, tmp_path / "c2", 2)
    assert sorted(L.coord.derived) == [0, 1]
    assert "CHECKPOINT_CAPTURE_BANKS" not in capsys.readouterr().out


def test_second_capture_reuses_unchanged_banks_and_writes_the_same_manifest(tmp_path: Path, capsys):
    reference = _learner()
    _save(reference, tmp_path / "ref1", 1)
    _train_a_step(reference)
    full = _save(reference, tmp_path / "ref2", 2)

    _enable(tmp_path)
    L = _learner()
    first = _save(L, tmp_path / "c1", 1)
    assert sorted(L.coord.derived) == [0, 1], "nothing to reuse at the first capture"
    _train_a_step(L)
    second = _save(L, tmp_path / "c2", 2)
    assert L.coord.derived == [], "an unchanged bank was unpacked and repacked again"
    assert second.manifest == full.manifest, "a capture that reuses banks must write the manifest of a full capture"
    assert 'CHECKPOINT_CAPTURE_BANKS {"derived_again": 0, "reused_from_reference": 2}' in capsys.readouterr().out
    needed = set(ckpt._ref_digests(F.unpack(second.manifest)["state"]))
    assert needed <= {p.name for p in (tmp_path / "c2").iterdir()}, "every referenced chunk must be in the new checkpoint"
    # and it restores
    fresh = _learner()
    for s in fresh.states:
        s.t_up.zero_(); s.t_dn.zero_()
    specs = {k: F.TensorSpec(k, str(v.dtype).removeprefix("torch."), tuple(v.shape), tuple(f"d{i}" for i in range(v.ndim)))
             for k, v in fresh.model.state_dict().items()}
    backend = SimpleNamespace(context=fresh.ctx, bindings=fresh.bindings, specs=specs,
                              _model_state_layout_only=lambda: None, permission=None)
    ckpt.restore(backend, ckpt.CheckpointBundle.open(tmp_path / "c2"), SimpleNamespace(digest=second.digest),
                 progress_interval_s=0)
    assert torch.equal(fresh.states[1].t_up, L.states[1].t_up)


def test_a_changed_bank_is_rebuilt(tmp_path: Path):
    _enable(tmp_path)
    L = _learner()
    _save(L, tmp_path / "c1", 1)
    L.states[1].t_up[0, 0] = 1 if int(L.states[1].t_up[0, 0]) != 1 else 0   # an expert install changed bank 1
    _save(L, tmp_path / "c2", 2)
    assert L.coord.derived == [1]


def test_a_version_change_without_a_byte_change_is_rebuilt(tmp_path: Path):
    _enable(tmp_path)
    L = _learner()
    _save(L, tmp_path / "c1", 1)
    L.coord.versions[0][2] = 7     # the row binding covers the version: the old subtree is no longer right
    second = _save(L, tmp_path / "c2", 2)
    assert L.coord.derived == [0]
    assert "binding-0-2-v7" in repr(F.unpack(second.manifest)["state"]["coordinator"]["offnode_code_banks"]["0"]["row_checksums"])


def test_missing_or_corrupt_reference_chunk_falls_back_to_rebuilding(tmp_path: Path):
    _enable(tmp_path)
    L = _learner()
    first = _save(L, tmp_path / "c1", 1)
    state = F.unpack(first.manifest)["state"]
    bank0 = list(ckpt._ref_digests(state["coordinator"]["offnode_code_banks"]["0"]))
    bank1 = list(ckpt._ref_digests(state["coordinator"]["offnode_code_banks"]["1"]))
    (tmp_path / "c1" / bank0[0]).unlink()
    victim = tmp_path / "c1" / bank1[-1]
    victim.write_bytes(b"\x00" * victim.stat().st_size)
    second = _save(L, tmp_path / "c2", 2)
    assert sorted(L.coord.derived) == [0, 1]
    for digest in bank0 + bank1:
        import hashlib
        assert hashlib.sha256((tmp_path / "c2" / digest).read_bytes()).hexdigest() == digest


def test_a_fingerprint_error_only_costs_the_reuse(tmp_path: Path, capsys):
    _enable(tmp_path)
    L = _learner()
    _save(L, tmp_path / "c1", 1)
    L.coord.fingerprint_error = True
    _save(L, tmp_path / "c2", 2)
    assert sorted(L.coord.derived) == [0, 1]
    assert "CHECKPOINT_BANK_REUSE_UNAVAILABLE" in capsys.readouterr().out


def test_capture_after_a_restore_reuses_the_restored_checkpoint(tmp_path: Path):
    writer = _learner()
    first = _save(writer, tmp_path / "c1", 1)
    _enable(tmp_path)
    L = _learner()
    for s in L.states:
        s.t_up.zero_(); s.t_dn.zero_()
    specs = {k: F.TensorSpec(k, str(v.dtype).removeprefix("torch."), tuple(v.shape), tuple(f"d{i}" for i in range(v.ndim)))
             for k, v in L.model.state_dict().items()}
    backend = SimpleNamespace(context=L.ctx, bindings=L.bindings, specs=specs,
                              _model_state_layout_only=lambda: None, permission=None)
    ckpt.restore(backend, ckpt.CheckpointBundle.open(tmp_path / "c1"), SimpleNamespace(digest=first.digest),
                 progress_interval_s=0)
    _train_a_step(L)
    _save(L, tmp_path / "c2", 2)
    assert L.coord.derived == []
