"""A joining learner that fetches less reaches exactly the state of one that fetches everything.

A checkpoint stores every expert bank twice (the bank object, and the coordinator's rows in a
second 2-bit coding).  With the learner-local option ``join_derive_coordinator_banks`` the second
copy is not fetched: it is re-coded from the first and used only if every derived chunk has the
digest the authenticated manifest lists.  With ``join_spill_dir`` a chunk the manifest references
twice is fetched once.

These tests drive the real checkpoint writer and the real restore (chunking, sha256 per chunk,
load order, read-back of the whole resident state against the manifest) on a small CPU state.
The coordinator is a stand-in that uses the real row packer and unpacker of the coordinator
(``_pack_ternary_codes``, ``_unpack_ternary_codes``); the bank objects are the real
``LogicalBankCheckpoint`` in both of its codings (int8 as on a CPU build, packed 2-bit as on the
launch machine, produced by the real ``pack_ternary_2bit``).

What "same state" means here: after the restore, the hash tree of EVERY state object (model,
both encodings of the banks, runtime copy, optimizer moments) equals the manifest's, with and
without the options.  Optimizer moments are therefore NOT excepted: the diet built here does not
touch them.  (Starting a joiner at zero moments was examined and not built; see JOIN_DIET.md.)
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.backends.spark_gb10 import checkpoint as ckpt
from mesh.backends.spark_gb10.backend import BackendContext, LearnerBindings
from mesh.backends.spark_gb10.streaming import Deferred
from mesh.model.federated_relora import _pack_ternary_codes, _unpack_ternary_codes
from mesh.model.triton_ternary_native import pack_ternary_2bit, unpack_ternary_2bit
from mesh.participant import local_options as LO
from mesh.runtime.fleet_formats import tensors as F
from mesh.wire.status import DynError

EXPERTS, INTER, LATENT = 6, 1024, 2048      # int8 "up" of one bank is 12 MiB: two 8 MiB chunks
NUMEL = INTER * LATENT


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    LO.reset()
    monkeypatch.delenv("MESH_CKPT_FAST_RESTORE", raising=False)
    yield
    LO.reset()


class _Bank:
    """The fields of the expert state that LogicalBankCheckpoint reads, in one of its two codings."""

    def __init__(self, seed: int, packed: bool):
        g = torch.Generator().manual_seed(seed)
        up = torch.randint(-1, 2, (EXPERTS, INTER, LATENT), dtype=torch.int8, generator=g)
        dn = torch.randint(-1, 2, (EXPERTS, LATENT, INTER), dtype=torch.int8, generator=g)
        self.packed = packed
        self.a_up = torch.rand(EXPERTS, generator=g) + 0.5
        self.a_dn = torch.rand(EXPERTS, generator=g) + 0.5
        self.t_gate = None
        self._ternary2_cache_is_source, self._ternary2_cache, self.has_compact_fp4_source = False, None, False
        if packed:
            self._packed_source_up, self._packed_source_dn = pack_ternary_2bit(up), pack_ternary_2bit(dn)
            self.t_up = self.t_dn = torch.empty(0, dtype=torch.int8)
        else:
            self._packed_source_up = self._packed_source_dn = None
            self.t_up, self.t_dn = up, dn

    def trits(self):
        if self.packed:
            return (unpack_ternary_2bit(self._packed_source_up, EXPERTS * NUMEL).reshape(EXPERTS, NUMEL),
                    unpack_ternary_2bit(self._packed_source_dn, EXPERTS * NUMEL).reshape(EXPERTS, NUMEL))
        return self.t_up.reshape(EXPERTS, NUMEL), self.t_dn.reshape(EXPERTS, NUMEL)

    def install(self, expert, up, dn):
        if self.packed:
            self._packed_source_up.view(EXPERTS, -1)[expert] = pack_ternary_2bit(up)
            self._packed_source_dn.view(EXPERTS, -1)[expert] = pack_ternary_2bit(dn)
        else:
            self.t_up[expert] = up.reshape(INTER, LATENT)
            self.t_dn[expert] = dn.reshape(LATENT, INTER)

    def wipe(self):
        for t in (self._packed_source_up, self._packed_source_dn, self.t_up, self.t_dn, self.a_up, self.a_dn):
            if t is not None:
                t.zero_()


class _Coordinator:
    """Rows of every bank in the coordinator's coding, plus a copy of the runtime tensor."""

    def __init__(self, banks, runtime, offnode):
        self.banks, self.runtime, self.offnode = banks, runtime, offnode

    def _rows(self, i):
        up, dn = self.banks[i].trits()
        ids = self.offnode[i]
        codes = torch.stack([up[ids], dn[ids]], dim=1)                      # (rows, 2, NUMEL) int8
        return dict(expert_ids=list(ids), codes=_pack_ternary_codes(codes),
                    row_checksums=[f"binding-{i}-{e}" for e in ids])

    def checkpoint_state(self, skip_banks=()):
        return dict(schema=10, runtime_copy=self.runtime["carry"],
                    offnode_code_banks={str(i): Deferred(lambda i=i: self._rows(i)) for i in range(len(self.banks))})

    def state_dict(self):
        return self.checkpoint_state()

    def load_state_dict(self, row):
        raise AssertionError("the restore uses load_checkpoint_state")

    def load_checkpoint_state(self, row, bundle):
        payload = ckpt._decode(row, bundle)
        self.runtime["carry"].copy_(payload["runtime_copy"])
        for key, bank in payload["offnode_code_banks"].items():
            trits = _unpack_ternary_codes(bank["codes"], NUMEL)              # refuses a reserved bit pattern
            for position, expert in enumerate(bank["expert_ids"]):
                self.banks[int(key)].install(expert, trits[position, 0], trits[position, 1])


class _Counting:
    """A fetched checkpoint: no local directory, every chunk read is counted."""

    def __init__(self, directory: Path):
        self.directory, self.reads = directory, []

    def __call__(self, digest):
        self.reads.append(digest)
        return (self.directory / digest).read_bytes()


def _setup(tmp_path: Path, *, packed: bool, offnode=None):
    torch.manual_seed(7)
    model = torch.nn.Linear(8, 8)
    banks = [_Bank(1, packed), _Bank(2, packed)]
    offnode = offnode or [list(range(EXPERTS)), list(range(EXPERTS))]
    runtime = {"carry": torch.rand(3 * 1024 * 1024)}                         # 12 MiB, referenced twice
    coord = _Coordinator(banks, runtime, offnode)
    moments = {"exp_avg": torch.rand(4096), "step": 3}
    optimizer = SimpleNamespace(state_dict=lambda: moments,
                                load_state_dict=lambda s: moments["exp_avg"].copy_(s["exp_avg"]))
    runtime_object = SimpleNamespace(state_dict=lambda: runtime,
                                     load_state_dict=lambda s: runtime["carry"].copy_(s["carry"]))
    objects = {"model": model, "optimizer": optimizer, "coordinator": coord,
               "bank_0": ckpt.LogicalBankCheckpoint(banks[0]), "bank_1": ckpt.LogicalBankCheckpoint(banks[1]),
               "runtime_0": runtime_object}
    bindings = LearnerBindings(
        model=model, state_objects=objects,
        restore_order=("coordinator", "bank_0", "bank_1", "runtime_0", "model", "optimizer"),
        zero_grad=lambda: None, loss_sum=lambda *a: None, optimizer_step=lambda *a: None,
        numerics=SimpleNamespace(verify_initialization=lambda: None), refresh_execution=lambda: None, device="cpu")
    ctx = BackendContext(run_genesis_id="1" * 32, run_id="2" * 32, lineage_id="3" * 32,
                         recipe_digest=b"\x04" * 32, execution_profile="cpu")
    specs = {k: F.TensorSpec(k, str(v.dtype).removeprefix("torch."), tuple(v.shape), tuple(f"d{i}" for i in range(v.ndim)))
             for k, v in model.state_dict().items()}
    saved = ckpt.save(bindings, context=ctx, directory=tmp_path / "ckpt", steps=3, tokens=9, elapsed_ns=1)
    source = _Counting(tmp_path / "ckpt")
    fetched = ckpt.CheckpointBundle(None, saved.manifest, source)
    backend = SimpleNamespace(context=ctx, bindings=bindings, specs=specs,
                              _model_state_layout_only=lambda: None, permission=None)

    def wipe():
        """A fresh process: nothing of the checkpoint is resident."""
        for bank in banks:
            bank.wipe()
        runtime["carry"].zero_()
        moments["exp_avg"].zero_()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        source.reads.clear()

    return SimpleNamespace(backend=backend, bundle=fetched, authority=SimpleNamespace(digest=fetched.digest),
                           source=source, wipe=wipe, objects=objects, row=F.unpack(saved.manifest), tmp=tmp_path)


def _resident_state(objects):
    """Hash tree of every state object as it is resident now (what the restore's read-back compares)."""
    return F.pack({name: ckpt._tree(getattr(obj, "checkpoint_state", obj.state_dict)(), lambda d, r: None)
                   for name, obj in objects.items()})


def _sizes(env):
    sizes = {p.name: p.stat().st_size for p in (env.tmp / "ckpt").iterdir() if len(p.name) == 64}
    codes = [d for bank in env.row["state"]["coordinator"]["offnode_code_banks"].values()
             for d in bank["codes"][ckpt.REF][2]]
    return sizes, codes


def _options(tmp_path, **options):
    LO.write(tmp_path, options)
    LO.install(tmp_path)


def test_bank_recoding_equals_the_coordinators_packer():
    """Codec exactness against the two real packers, including a width that needs padding."""
    from mesh.backends.spark_gb10 import join_diet
    g = torch.Generator().manual_seed(11)
    trits = torch.randint(-1, 2, (5, 4096), dtype=torch.int8, generator=g)
    bank_bytes = pack_ternary_2bit(trits).reshape(5, -1).numpy()
    assert (join_diet.recode_bank_bytes(bank_bytes) == _pack_ternary_codes(trits).numpy()).all()
    odd = torch.randint(-1, 2, (3, 4099), dtype=torch.int8, generator=g)
    assert (join_diet.pack_rows_int8(odd.numpy()) == _pack_ternary_codes(odd).numpy()).all()
    assert int(join_diet.recode_bank_bytes(torch.tensor([0xFF], dtype=torch.uint8).numpy())[0]) == 0xFF, \
        "the reserved field value must stay reserved"


@pytest.mark.parametrize("packed", [False, True], ids=["int8-bank", "packed-2bit-bank"])
def test_default_join_fetches_every_chunk_as_before(tmp_path: Path, packed, capsys):
    """Parity: without the options the restore asks the source for exactly the manifest's chunks."""
    env = _setup(tmp_path, packed=packed)
    env.wipe()
    ckpt.restore(env.backend, env.bundle, env.authority, progress_interval_s=0)
    sizes, codes = _sizes(env)
    assert set(env.source.reads) == set(sizes), "the default join must fetch every distinct chunk"
    assert set(codes) <= set(env.source.reads)
    assert "CHECKPOINT_JOIN_DIET" not in capsys.readouterr().out
    assert _resident_state(env.objects) == F.pack(env.row["state"])


@pytest.mark.parametrize("packed", [False, True], ids=["int8-bank", "packed-2bit-bank"])
def test_diet_join_reaches_the_same_state_without_fetching_the_second_bank_copy(tmp_path: Path, packed, capsys):
    env = _setup(tmp_path, packed=packed, offnode=[list(range(EXPERTS)), [0, 2, 3, 5]])
    sizes, codes = _sizes(env)

    env.wipe()
    ckpt.restore(env.backend, env.bundle, env.authority, progress_interval_s=0)
    full_state, full_reads = _resident_state(env.objects), list(env.source.reads)

    env.wipe()
    _options(tmp_path, join_derive_coordinator_banks=True)
    ckpt.restore(env.backend, env.bundle, env.authority, progress_interval_s=0)
    diet_state, diet_reads = _resident_state(env.objects), list(env.source.reads)

    assert diet_state == full_state == F.pack(env.row["state"]), "the diet join must end in the full join's state"
    assert not set(codes) & set(diet_reads), "a chunk of the coordinator's bank copy was fetched"
    bank_chunks = [d for name in ("bank_0", "bank_1") for side in ("up", "down")
                   for d in env.row["state"][name][side][ckpt.REF][2]]
    assert all(diet_reads.count(d) == 1 for d in bank_chunks), "a bank object's chunk was fetched twice"
    saved = sum(sizes[d] for d in full_reads) - sum(sizes[d] for d in diet_reads)
    assert saved >= sum(sizes[d] for d in set(codes)) > 0
    out = capsys.readouterr().out
    assert '"banks_derived": 2' in out and '"banks_fetched_instead": 0' in out


def test_disagreeing_bank_copies_are_fetched_and_refused_as_without_the_option(tmp_path: Path, capsys):
    """A checkpoint whose two codings of a bank differ: the derived chunks do not have the manifest's
    digests, so the real ones are fetched and the restore ends exactly as it does by default."""
    env = _setup(tmp_path, packed=True)
    row = env.row
    other = _Bank(99, True)
    forged = tmp_path / "forged"
    forged.mkdir()
    for chunk in (tmp_path / "ckpt").iterdir():
        if len(chunk.name) == 64:
            (forged / chunk.name).write_bytes(chunk.read_bytes())
    row["state"]["bank_0"] = ckpt._tree(ckpt.LogicalBankCheckpoint(other).state_dict(),
                                         lambda d, raw: (forged / d).write_bytes(raw))
    source = _Counting(forged)
    bundle = ckpt.CheckpointBundle(None, F.pack(row), source)
    authority = SimpleNamespace(digest=bundle.digest)
    codes_0 = set(row["state"]["coordinator"]["offnode_code_banks"]["0"]["codes"][ckpt.REF][2])

    env.wipe()
    with pytest.raises(DynError, match="final checkpoint readback differs: coordinator"):
        ckpt.restore(env.backend, bundle, authority, progress_interval_s=0)

    env.wipe()
    source.reads.clear()
    _options(tmp_path, join_derive_coordinator_banks=True)
    with pytest.raises(DynError, match="final checkpoint readback differs: coordinator"):
        ckpt.restore(env.backend, bundle, authority, progress_interval_s=0)
    assert codes_0 <= set(source.reads), "the real chunks must be fetched when the derivation does not match"
    out = capsys.readouterr().out
    assert "CHECKPOINT_JOIN_DIET_FETCHED_INSTEAD key=0" in out and '"banks_derived": 1' in out


def test_spill_directory_fetches_a_twice_referenced_chunk_once(tmp_path: Path, monkeypatch):
    """At launch size the restore's memory cache cannot hold a chunk until its second reference
    (the cache is at most 4 GiB, the references are tens of GiB apart); a cache of zero bytes
    stands for that here."""
    monkeypatch.setattr(ckpt, "_default_restore_capacity", lambda default=0: 0)
    env = _setup(tmp_path, packed=True)
    twice = set(env.row["state"]["runtime_0"]["carry"][ckpt.REF][2])
    assert twice == set(env.row["state"]["coordinator"]["runtime_copy"][ckpt.REF][2]) and len(twice) == 2

    env.wipe()
    ckpt.restore(env.backend, env.bundle, env.authority, progress_interval_s=0)
    assert all(env.source.reads.count(d) == 2 for d in twice), "base behaviour: fetched once per reference"

    env.wipe()
    spill = tmp_path / "spill"
    spill.mkdir()
    _options(tmp_path, join_spill_dir=str(spill), join_derive_coordinator_banks=True)
    ckpt.restore(env.backend, env.bundle, env.authority, progress_interval_s=0)
    assert all(env.source.reads.count(d) == 1 for d in env.source.reads), "a chunk was fetched twice"
    assert _resident_state(env.objects) == F.pack(env.row["state"])
    assert list(spill.iterdir()) == [], "the restore must remove what it kept"


def test_a_damaged_kept_chunk_is_fetched_again(tmp_path: Path, monkeypatch):
    from mesh.backends.spark_gb10 import join_diet
    monkeypatch.setattr(ckpt, "_default_restore_capacity", lambda default=0: 0)
    env = _setup(tmp_path, packed=True)
    twice = list(env.row["state"]["runtime_0"]["carry"][ckpt.REF][2])
    spill = tmp_path / "spill"
    spill.mkdir()
    original = join_diet._Spill.put

    def damaging(self, digest, raw):
        original(self, digest, raw if digest != twice[0] else raw[:-1] + bytes([raw[-1] ^ 1]))

    monkeypatch.setattr(join_diet._Spill, "put", damaging)
    env.wipe()
    _options(tmp_path, join_spill_dir=str(spill))
    ckpt.restore(env.backend, env.bundle, env.authority, progress_interval_s=0)
    assert env.source.reads.count(twice[0]) == 2 and env.source.reads.count(twice[1]) == 1
    assert _resident_state(env.objects) == F.pack(env.row["state"])


def test_options_are_not_environment_variables_and_a_local_checkpoint_is_untouched(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("MESH_JOIN_DERIVE_COORDINATOR_BANKS", "1")
    monkeypatch.setenv("MESH_JOIN_SPILL_DIR", str(tmp_path))
    env = _setup(tmp_path, packed=True)
    _sizes_, codes = _sizes(env)
    env.wipe()
    ckpt.restore(env.backend, env.bundle, env.authority, progress_interval_s=0)
    assert set(codes) <= set(env.source.reads)

    # A checkpoint on the learner's own disk is read as before even with the options set.
    env.wipe()
    _options(tmp_path, join_derive_coordinator_banks=True)
    local = ckpt.CheckpointBundle.open(tmp_path / "ckpt")
    ckpt.restore(env.backend, local, SimpleNamespace(digest=local.digest), progress_interval_s=0)
    assert "CHECKPOINT_JOIN_DIET" not in capsys.readouterr().out
    assert _resident_state(env.objects) == F.pack(env.row["state"])

    with pytest.raises(ValueError, match="absolute"):
        LO.validate({"join_spill_dir": "relative/dir"})
