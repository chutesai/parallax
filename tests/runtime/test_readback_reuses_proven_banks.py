"""Restore read-back does not derive an expert bank a second time when the resident bank is the manifest's.

Measured on both real machines (stack samples, an unpublished measurement): the
read-back of a restore spends 271-348 s of its 315-412 s in one place: for each of 1,920 expert rows
it unpacks the resident bank to int8 on the device, copies it to the host and repacks it, 8 rows at a
time on one thread, to rebuild the coordinator's second encoding of bytes the bank object's own
read-back hashes anyway.

With the learner-local option ``reuse_verified_expert_banks`` the resident banks are hashed first and
a bank whose hash tree equals the manifest's, for the rows this learner holds off-node, is not
derived again.  What still guards each resident row is unchanged: the row bindings checked when the
coordinator loaded, and the expert verification after every restore, which recomputes each resident
row's checksum against its expectation; the restore drops cached row checksums so that verification
cannot be short-circuited.  The one thing given up is stated by the last test: a checkpoint whose two
encodings of a bank disagree is refused by the restore itself only without the option; with it, the
expert verification is what refuses.  Default: unchanged.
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
from mesh.wire.status import DynError

ROWS, WIDTH = 4, 4096


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    LO.reset()
    monkeypatch.delenv("MESH_CKPT_FAST_RESTORE", raising=False)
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
    """Second encoding of the banks: per runtime, the rows' codes (here: up and down side by side)."""

    def __init__(self, states, install=(0, 1)):
        self.states, self.install, self.derived = states, set(install), []
        self.offnode = {}
        self.coordinator = SimpleNamespace(_verified_row_checksum_cache={(0, 0): "cached-at-load"})

    def offnode_ids(self, i):
        return self.offnode.get(i, list(range(ROWS)))

    def _derive(self, i):
        self.derived.append(i)
        s = self.states[i]
        return dict(expert_ids=list(range(ROWS)), codes=torch.cat([s.t_up, s.t_dn], dim=1).clone(),
                    row_checksums=[f"binding-{i}-{e}" for e in range(ROWS)])

    def checkpoint_state(self, skip_banks=()):
        skip = {str(k) for k in skip_banks}
        return dict(schema=10, offnode_code_banks={
            str(i): Deferred(lambda i=i: self._derive(i)) for i in range(len(self.states)) if str(i) not in skip})

    def state_dict(self):
        return self.checkpoint_state()

    def load_state_dict(self, row):
        raise AssertionError("the restore uses load_checkpoint_state")

    def load_checkpoint_state(self, row, bundle):
        payload = ckpt._decode(row, bundle)
        for key, bank in payload["offnode_code_banks"].items():
            if int(key) in self.install:  # the real load verifies every row binding, then installs the rows
                s = self.states[int(key)]
                s.t_up.copy_(bank["codes"][:, :WIDTH])
                s.t_dn.copy_(bank["codes"][:, WIDTH:])


def _setup(tmp_path: Path, *, install=(0, 1)):
    model = torch.nn.Linear(4, 4)
    states = [_bank_state(1), _bank_state(2)]
    coord = _Coordinator(states, install=install)
    optimizer = SimpleNamespace(state_dict=lambda: {"step": 3}, load_state_dict=lambda s: None)
    objects = {"model": model, "optimizer": optimizer, "coordinator": coord,
               "bank_0": ckpt.LogicalBankCheckpoint(states[0]), "bank_1": ckpt.LogicalBankCheckpoint(states[1])}
    bindings = LearnerBindings(
        model=model, state_objects=objects, restore_order=("coordinator", "bank_0", "bank_1", "model", "optimizer"),
        zero_grad=lambda: None, loss_sum=lambda *a: None, optimizer_step=lambda *a: None,
        numerics=SimpleNamespace(verify_initialization=lambda: None), refresh_execution=lambda: None, device="cpu")
    ctx = BackendContext(run_genesis_id="1" * 32, run_id="2" * 32, lineage_id="3" * 32,
                         recipe_digest=b"\x04" * 32, execution_profile="cpu")
    specs = {k: F.TensorSpec(k, str(v.dtype).removeprefix("torch."), tuple(v.shape), tuple(f"d{i}" for i in range(v.ndim)))
             for k, v in model.state_dict().items()}
    bundle = ckpt.save(bindings, context=ctx, directory=tmp_path / "ckpt", steps=3, tokens=9, elapsed_ns=1)
    backend = SimpleNamespace(context=ctx, bindings=bindings, specs=specs,
                              _model_state_layout_only=lambda: None, permission=None)
    coord.derived.clear()
    return backend, bundle, SimpleNamespace(digest=bundle.digest), coord, states, objects


def _wipe(states):
    """A fresh process: construction leaves empty banks; only the restore fills them."""
    for s in states:
        for t in (s.t_up, s.t_dn):
            t.zero_()


def test_default_derives_every_bank_again(tmp_path: Path, capsys):
    backend, bundle, authority, coord, states, objects = _setup(tmp_path)
    _wipe(states)
    ckpt.restore(backend, bundle, authority, progress_interval_s=0)
    assert sorted(coord.derived) == [0, 1]
    assert "CHECKPOINT_READBACK_BANKS" not in capsys.readouterr().out


def test_option_skips_banks_whose_resident_bytes_are_the_manifests(tmp_path: Path, capsys):
    backend, bundle, authority, coord, states, objects = _setup(tmp_path)
    expected = [(s.t_up.clone(), s.t_dn.clone()) for s in states]
    _wipe(states)
    LO.write(tmp_path, {"reuse_verified_expert_banks": True})
    LO.install(tmp_path)
    ckpt.restore(backend, bundle, authority, progress_interval_s=0)
    assert coord.derived == [], "a bank whose resident bytes equal the manifest was unpacked and repacked again"
    for s, (up, dn) in zip(states, expected):
        assert torch.equal(s.t_up, up) and torch.equal(s.t_dn, dn)
    out = capsys.readouterr().out
    assert 'CHECKPOINT_READBACK_BANKS {"derived_again": 0, "resident_bank_equals_manifest": 2}' in out
    assert coord.coordinator._verified_row_checksum_cache == {}, "expert verification must recompute every row"


def test_a_bank_with_other_rows_than_the_manifest_is_still_derived(tmp_path: Path):
    backend, bundle, authority, coord, states, objects = _setup(tmp_path)
    _wipe(states)
    coord.offnode[1] = [0, 1, 2]   # this learner does not hold row 3 of runtime 1 off-node
    LO.write(tmp_path, {"reuse_verified_expert_banks": True})
    LO.install(tmp_path)
    ckpt.restore(backend, bundle, authority, progress_interval_s=0)
    assert coord.derived == [1]


def test_resident_bank_that_differs_from_the_manifest_refuses(tmp_path: Path):
    backend, bundle, authority, coord, states, objects = _setup(tmp_path)
    _wipe(states)
    LO.write(tmp_path, {"reuse_verified_expert_banks": True})
    LO.install(tmp_path)

    def later_loader_damages_a_bank(_row):   # the read-back exists for exactly this: a later loader's side effect
        states[0].t_up[0, 0] = 1 if int(states[0].t_up[0, 0]) != 1 else 0

    backend.bindings.state_objects["optimizer"].load_state_dict = later_loader_damages_a_bank
    with pytest.raises(DynError, match="final checkpoint readback differs"):
        ckpt.restore(backend, bundle, authority, progress_interval_s=0)


def _forge_disagreeing_checkpoint(tmp_path, bundle, states):
    """The coordinator's rows say A; the bank object of runtime 0 says B."""
    row = F.unpack(bundle.manifest)
    other = _bank_state(99)
    forged_dir = tmp_path / "forged"
    forged_dir.mkdir()
    for chunk in (tmp_path / "ckpt").iterdir():
        if chunk.name != "manifest.cbor":
            (forged_dir / chunk.name).write_bytes(chunk.read_bytes())

    def put(digest, raw):
        (forged_dir / digest).write_bytes(raw)

    row["state"]["bank_0"] = ckpt._tree(dict(encoding="int8", up=other.t_up, down=other.t_dn,
                                             up_scales=states[0].a_up, down_scales=states[0].a_dn), put)
    (forged_dir / "manifest.cbor").write_bytes(F.pack(row))
    return ckpt.CheckpointBundle.open(forged_dir), other


def test_checkpoint_whose_two_encodings_disagree(tmp_path: Path):
    backend, bundle, authority, coord, states, objects = _setup(tmp_path)
    rows_a = torch.cat([states[0].t_up, states[0].t_dn], dim=1).clone()   # what the row bindings cover
    forged, other = _forge_disagreeing_checkpoint(tmp_path, bundle, states)

    # Without the option the restore itself refuses.
    _wipe(states)
    with pytest.raises(DynError, match="final checkpoint readback differs: coordinator"):
        ckpt.restore(backend, forged, SimpleNamespace(digest=forged.digest), progress_interval_s=0)

    # With the option the restore passes with the bank object's bytes resident, the cached row
    # checksums are gone, and the expert verification that follows (resident rows against the
    # expectations the bindings were made from) is what refuses.
    _wipe(states)
    coord.derived.clear()
    coord.coordinator._verified_row_checksum_cache = {(0, 0): "cached-at-load"}
    LO.write(tmp_path, {"reuse_verified_expert_banks": True})
    LO.install(tmp_path)
    ckpt.restore(backend, forged, SimpleNamespace(digest=forged.digest), progress_interval_s=0)
    assert torch.equal(states[0].t_up, other.t_up)
    assert coord.coordinator._verified_row_checksum_cache == {}
    resident_rows = torch.cat([states[0].t_up, states[0].t_dn], dim=1)
    assert not torch.equal(resident_rows, rows_a), "expert verification sees rows that differ from their expectations"


def test_option_is_not_an_environment_variable(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MESH_REUSE_VERIFIED_EXPERT_BANKS", "1")
    backend, bundle, authority, coord, states, objects = _setup(tmp_path)
    _wipe(states)
    ckpt.restore(backend, bundle, authority, progress_interval_s=0)
    assert sorted(coord.derived) == [0, 1]


def _count_bank_chunk_reads(bundle, monkeypatch):
    row = F.unpack(bundle.manifest)
    bank_chunks = {name: set(ckpt._ref_digests(row["state"][name])) for name in ("bank_0", "bank_1")}
    other = set(ckpt._ref_digests({k: v for k, v in row["state"].items() if not k.startswith("bank_")}))
    reads = {"bank_0": 0, "bank_1": 0}
    original = type(bundle).get

    def counting(self, digest):
        for name, digests in bank_chunks.items():
            if digest in digests and digest not in other:
                reads[name] += 1
        return original(self, digest)

    monkeypatch.setattr(type(bundle), "get", counting)
    return reads


def test_a_bank_the_coordinator_already_installed_is_not_fetched(tmp_path: Path, monkeypatch, capsys):
    """At a cold join every chunk is a download: 14.09 GB of bank objects whose bytes the coordinator's
    rows (another 14.09 GB) may already have put in place.  Verify by digest, fetch only on a difference."""
    backend, bundle, authority, coord, states, objects = _setup(tmp_path, install=(0,))
    for s in states:                      # the scales are not part of the coordinator's rows in this fake
        s.t_up.zero_(); s.t_dn.zero_()
    reads = _count_bank_chunk_reads(bundle, monkeypatch)
    monkeypatch.setenv("MESH_CKPT_FAST_RESTORE", "1")   # no separate pre-read pass, as for a fetched checkpoint
    LO.write(tmp_path, {"reuse_verified_expert_banks": True})
    LO.install(tmp_path)
    ckpt.restore(backend, bundle, authority, progress_interval_s=0)
    assert reads["bank_0"] == 0, "bank 0 was resident after the coordinator's load and was fetched anyway"
    assert reads["bank_1"] > 0, "bank 1 was not resident and must be loaded"
    assert 'CHECKPOINT_LOAD_BANKS {"already_resident_not_fetched": 1, "loaded": 1}' in capsys.readouterr().out


def test_default_fetches_every_bank(tmp_path: Path, monkeypatch):
    backend, bundle, authority, coord, states, objects = _setup(tmp_path)
    _wipe(states)
    reads = _count_bank_chunk_reads(bundle, monkeypatch)
    ckpt.restore(backend, bundle, authority, progress_interval_s=0)
    assert reads["bank_0"] > 0 and reads["bank_1"] > 0
