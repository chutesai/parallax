"""b129 OOM root cause: failed cohort installs must not retain their tensors.

On b129 a committed cohort whose post-commit bookkeeping raised kept its 256
prepared states and the merged ``torch.cat`` copy alive through exception ->
traceback -> frame -> local cycles until a gen-2 collection (rca_oom/
ROOT_CAUSE.md, repro_cycle.py: 922 MB retained, freed only by gc.collect(2)).

Every test here runs under ``gc.disable()``: reference counting alone must
free the cohort the moment the handler is done. The GPU variant is replaced
by weakrefs on CPU tensors (the retention is a Python object-graph property,
identical on either device); the CUDA check at the end runs where available.
"""

from __future__ import annotations

import contextlib
import gc
import os
import time
import types
import weakref

import pytest
import torch

from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
from mesh.runtime.async_expert_state import (
    AsyncExpertStateReceiver,
    CommittedInstallError,
    DoubleBufferedExpertState,
    ExpertStateKey,
    InstallErrorRecord,
    install_error_record,
    scrub_exception,
)
from tests.runtime.test_async_expert_state import _artifact


@contextlib.contextmanager
def _gc_off():
    was = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


# --- a stub bridge around the REAL apply_prepared_many ------------------------


class _Install:
    """Stands in for PreparedAsyncFederatedInstall: one tensor per member."""

    def __init__(self, index: int, numel: int = 4096, device="cpu"):
        self.index = index
        self.code_install = types.SimpleNamespace(
            rows=torch.full((numel,), float(index), device=device),
            index=index,
        )


def _stub_bridge(*, bookkeeping_fails=(), commit_fails=False, device="cpu", bank=None):
    """`self` for FederatedReLoRAAsyncBridge.apply_prepared_many: merge =
    torch.cat (the real merge's memory shape), commit writes into `bank`."""
    merged_refs: list = []
    commits: list = []
    bookkept: list = []

    def merge(code_installs):
        merged = types.SimpleNamespace(
            rows=torch.cat([c.rows for c in code_installs]),
            indices=[c.index for c in code_installs],
        )
        merged_refs.append(weakref.ref(merged.rows))
        return merged

    def commit(merged, require_ready=False):
        commits.append(list(merged.indices))
        if commit_fails:
            return False
        if bank is not None:
            for index in merged.indices:
                bank[index] = True
        return True

    def bookkeeping(prepared):
        bookkept.append(prepared.index)
        # real bookkeeping allocates many small containers per member, so
        # young collections would run mid-loop; gc is disabled here and the
        # cohort must STILL be freed by refcount alone.
        _junk = [{"k": j} for j in range(200)]
        del _junk
        if prepared.index in bookkeeping_fails or "all" in bookkeeping_fails:
            raise RuntimeError(
                "cannot advance a factor wire reference that was never committed"
            )

    stub = types.SimpleNamespace()
    stub.coordinator = types.SimpleNamespace(
        merge_prepared_code_installs=merge,
        commit_code_install=commit,
        runtimes=[types.SimpleNamespace(state=types.SimpleNamespace(device=torch.device(device)))],
    )
    stub._assert_commit_fresh = lambda prepared: None
    stub._merge_pair_support_telemetry = lambda: None
    stub._post_commit_bookkeeping = bookkeeping
    stub._audit_install_cohort = lambda landed: None
    stub._commit_cohort = types.MethodType(FederatedReLoRAAsyncBridge._commit_cohort, stub)
    stub._commit_or_die = types.MethodType(FederatedReLoRAAsyncBridge._commit_or_die, stub)
    stub._install_cohort = types.MethodType(FederatedReLoRAAsyncBridge._install_cohort, stub)
    stub._record_cohort_bookkeeping_error = (
        FederatedReLoRAAsyncBridge._record_cohort_bookkeeping_error
    )
    stub.merged_refs = merged_refs
    stub.commits = commits
    stub.bookkept = bookkept
    return stub


def _apply_many(stub, batch):
    return FederatedReLoRAAsyncBridge.apply_prepared_many(stub, batch)


def _receiver_style_call(stub, batch):
    """Exactly the receiver's handler shape: catch, keep a record."""
    record = None
    try:
        _apply_many(stub, batch)
    except Exception as error:  # noqa: BLE001
        record = install_error_record(error)
    return record


@pytest.fixture
def cohort_env(monkeypatch):
    monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1")
    yield monkeypatch


def test_weakref_method_detects_the_legacy_retention_cycle():
    """Control: the pre-fix pattern (`kept = error` in a frame on the
    traceback) DOES retain the tensor under gc.disable -- so the tests below
    measure something real."""

    def holder(tensor):
        local = tensor  # noqa: F841 - held by this frame
        raise RuntimeError("bookkeeping")

    with _gc_off():
        tensor = torch.zeros(1024)
        ref = weakref.ref(tensor)

        def legacy():
            first = None
            try:
                holder(tensor_arg)
            except RuntimeError as error:
                first = error
            raise CommittedInstallError("post-commit bookkeeping failed") from first

        tensor_arg = tensor
        del tensor
        kept = None
        try:
            legacy()
        except CommittedInstallError as error:
            kept = error
        del tensor_arg
        assert ref() is not None   # retained through the traceback frames
        scrub_exception(kept)
        del kept
        assert ref() is None


def test_failed_committed_cohort_retains_nothing(cohort_env):
    with _gc_off():
        stub = _stub_bridge(bookkeeping_fails={"all"})
        batch = [_Install(i) for i in range(64)]
        member_refs = [weakref.ref(p.code_install.rows) for p in batch]
        record = _receiver_style_call(stub, batch)
        del batch
        assert isinstance(record, InstallErrorRecord)
        assert record.committed and record.failed_members == 64
        assert "never committed" in record.text
        assert stub.merged_refs and all(ref() is None for ref in stub.merged_refs)
        assert all(ref() is None for ref in member_refs)


def test_first_member_failure_alone_retains_nothing(cohort_env):
    """The b129 shape: ONE member raises, 255 more bookkeeping calls run."""
    with _gc_off():
        stub = _stub_bridge(bookkeeping_fails={0})
        batch = [_Install(i) for i in range(256)]
        refs = [weakref.ref(p.code_install.rows) for p in batch]
        record = _receiver_style_call(stub, batch)
        del batch
        assert record.committed and record.failed_members == 1
        assert stub.bookkept == list(range(256))     # every member still bookkept
        assert all(ref() is None for ref in refs)
        assert all(ref() is None for ref in stub.merged_refs)


def test_raw_exception_from_apply_prepared_many_holds_no_cohort(cohort_env):
    """Even a caller that KEEPS the raw exception (no scrub) cannot pin the
    cohort once it clears the list it passed (apply_receiver_state_many does):
    the raising frames cleared theirs and the chained cause is gone."""
    with _gc_off():
        stub = _stub_bridge(bookkeeping_fails={"all"})
        batch = [_Install(i) for i in range(16)]
        refs = [weakref.ref(p.code_install.rows) for p in batch]
        kept = None
        try:
            FederatedReLoRAAsyncBridge.apply_prepared_many(stub, batch)
        except CommittedInstallError as error:
            kept = error
        batch.clear()
        assert kept is not None and kept.__cause__ is None
        assert all(ref() is None for ref in refs)
        assert all(ref() is None for ref in stub.merged_refs)


def test_nothing_committed_reraises_original_error_scrubbed(cohort_env):
    with _gc_off():
        stub = _stub_bridge(commit_fails=True)
        batch = [_Install(i) for i in range(6)]
        refs = [weakref.ref(p.code_install.rows) for p in batch]
        with pytest.raises(RuntimeError, match="failed to activate") as info:
            FederatedReLoRAAsyncBridge.apply_prepared_many(stub, batch)
        assert not getattr(info.value, "committed", False)
        assert getattr(info.value, "committed_count", None) is None
        batch.clear()
        del info
        assert all(ref() is None for ref in refs)
        assert stub.bookkept == []


def test_fatal_bookkeeping_error_still_propagates(cohort_env):
    stub = _stub_bridge()

    def fatal(prepared):
        error = RuntimeError("bank alpha corruption")
        error.fatal = True
        raise error

    stub._post_commit_bookkeeping = fatal
    with pytest.raises(RuntimeError, match="corruption") as info:
        _apply_many(stub, [_Install(i) for i in range(3)])
    assert getattr(info.value, "fatal", False)


# --- the REAL receiver ---------------------------------------------------------

A = ExpertStateKey(0, 3)
B = ExpertStateKey(0, 4)


def _bank():
    return DoubleBufferedExpertState({A: b"old", B: b"old"}, versions={A: 0, B: 0},
                                     checksums={A: "sum-0", B: "sum-0"})


def _receiver(apply_many, bank, prepared_refs):
    def prepare(artifact):
        value = types.SimpleNamespace(payload=artifact.payload, rows=torch.zeros(8192))
        prepared_refs.append(weakref.ref(value.rows))
        return value

    def apply(prepared):
        bank.apply(types.SimpleNamespace(artifact=prepared.artifact, value=prepared.value.payload))

    return AsyncExpertStateReceiver(
        active_versions=bank.versions, active_checksums=bank.checksums,
        prepare=prepare, apply=apply, apply_many=apply_many,
    )


def _drive(receiver, step, want, n=400):
    seen = []
    for _ in range(n):
        seen.extend(receiver.poll(completed_step=step))
        if len(seen) >= want:
            break
        time.sleep(0.001)
    return seen


def _ready_count(receiver):
    return sum(len(v) for v in receiver._ready.values())


def _stage_both_ready(receiver):
    """Stage A and B and wait until BOTH are prepared (before their due
    step), so they activate as one cohort."""
    receiver.poll(completed_step=100)
    assert receiver.stage(_artifact(key=A, source=100, activation=104, payload=b"one"))
    assert receiver.stage(_artifact(key=B, source=100, activation=104, payload=b"two"))
    for _ in range(1000):
        assert receiver.poll(completed_step=101) == ()
        if _ready_count(receiver) == 2:
            return
        time.sleep(0.001)
    raise AssertionError("prepares did not land")


@pytest.mark.parametrize("split", ["0", "1"])
def test_receiver_committed_cohort_error_retains_nothing(monkeypatch, split):
    monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1")
    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", split)
    bank = _bank()
    refs: list = []

    def apply_many(batch):
        for prepared in batch:
            bank.apply(types.SimpleNamespace(artifact=prepared.artifact, value=prepared.value.payload))
        holder = list(batch)  # noqa: F841 - a frame on the traceback holding the cohort
        raise CommittedInstallError("post-commit bookkeeping failed: RuntimeError('x')")

    receiver = _receiver(apply_many, bank, refs)
    try:
        with _gc_off():
            _stage_both_ready(receiver)
            seen = _drive(receiver, 104, 2)
            assert sorted(m.key for m in seen) == [A, B]
            assert receiver._rollback_obligations == []
            assert all(ref() is None for ref in refs), "cohort retained after poll"
        metrics = receiver.metrics()
        assert metrics["failed_cohorts"] == 1.0
        assert metrics["failed_cohort_members"] == 2.0
        assert metrics["post_commit_bookkeeping_errors"] == 2.0
    finally:
        receiver.close()


@pytest.mark.parametrize("split", ["0", "1"])
def test_receiver_failed_rollback_retains_no_tensors(monkeypatch, split):
    """A rollback that itself fails keeps its obligation (by design) -- but the
    obligation holds manifests and a frame-free record, never the cohort."""
    monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1")
    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", split)
    bank = _bank()
    refs: list = []

    def apply_many(batch):
        holder = list(batch)  # noqa: F841
        raise RuntimeError("cohort expert state failed to activate")

    receiver = _receiver(apply_many, bank, refs)
    try:
        def failing_rollback(*args, **kwargs):
            raise MemoryError("rollback allocation")

        monkeypatch.setattr(receiver, "_rollback_failed_applies", failing_rollback)
        with _gc_off():
            _stage_both_ready(receiver)
            for _ in range(400):
                assert receiver.poll(completed_step=104) == ()
                if receiver._rollback_obligations:
                    break
                time.sleep(0.001)
            assert len(receiver._rollback_obligations) == 1
            log, start, error = receiver._rollback_obligations[0]
            assert isinstance(error, InstallErrorRecord) and not error.committed
            assert start == 0
            for entry in log:
                assert not any(isinstance(v, torch.Tensor) for v in entry)
                assert not hasattr(entry[0], "value")
            assert all(ref() is None for ref in refs), "cohort retained by the obligation"
        # the rollback completes once it can, exactly as before
        monkeypatch.undo()
        monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1")
        monkeypatch.setenv("MESH_STATE_RECV_SPLIT", split)
        receiver.poll(completed_step=105)
        assert receiver._rollback_obligations == []
        assert receiver.active_versions[A] == 0 and receiver.active_versions[B] == 0
        assert {A, B} <= set(receiver._repair_required)
    finally:
        receiver.close()


def test_prepare_failure_error_is_scrubbed(monkeypatch):
    """A failed prepare's exception (worker frames with partial GPU state)
    is detached before the receiver records or retains it."""
    bank = _bank()
    refs: list = []

    def prepare(artifact):
        partial = torch.zeros(8192)
        refs.append(weakref.ref(partial))
        raise RuntimeError("prepare failed")

    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions, active_checksums=bank.checksums,
        prepare=prepare, apply=lambda p: None,
    )
    try:
        receiver.poll(completed_step=100)
        assert receiver.stage(_artifact(key=A, source=100, activation=104, payload=b"one"))
        for _ in range(500):
            receiver.poll(completed_step=100)
            if receiver.metrics().get("prepare_failures", 0.0) >= 1.0:
                break
            time.sleep(0.001)
        assert receiver.metrics()["prepare_failures"] >= 1.0
        with _gc_off():
            receiver.poll(completed_step=101)
            time.sleep(0.01)
            assert all(ref() is None for ref in refs)
    finally:
        receiver.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_failed_cohort_leaves_allocated_and_reserved_unchanged(cohort_env):
    device = torch.device("cuda")
    with _gc_off():
        for _ in range(2):   # warm the allocator so the second pass is steady state
            stub = _stub_bridge(bookkeeping_fails={"all"}, device="cuda")
            batch = [_Install(i, numel=900_000, device=device) for i in range(256)]
            torch.cuda.synchronize()
            base_alloc = torch.cuda.memory_allocated()
            base_reserved = torch.cuda.memory_reserved()
            record = _receiver_style_call(stub, batch)
            assert record.committed
            del batch
            torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() <= base_alloc - 256 * 900_000 * 4
        assert torch.cuda.memory_reserved() == base_reserved


# --- fixed prepare semaphore (b129 OOM RCA) --------------------------------------


def _plain_receiver(**kw):
    bank = _bank()
    return AsyncExpertStateReceiver(
        active_versions=bank.versions, active_checksums=bank.checksums,
        prepare=lambda a: a.payload, apply=lambda p: None, **kw,
    )


def test_ready_cap_is_a_fixed_semaphore_with_no_device_queries(monkeypatch):
    monkeypatch.setenv("MESH_STATE_READY_MAX", "256")
    monkeypatch.setenv("MESH_STATE_PRIORITY_SLOTS", "16")
    monkeypatch.setenv("MESH_STATE_MAX_APPLY_PER_POLL", "128")

    def no_query(*a, **k):
        raise AssertionError("admission must not read device memory")

    monkeypatch.setattr(torch.cuda, "mem_get_info", no_query)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", no_query)
    receiver = _plain_receiver(apply_many=lambda b: None)
    try:
        assert receiver._dynamic_ready_max() == 256
        assert receiver.prepare_slots() == (256, 16)
        assert receiver.max_cohort() == 128
        receiver._ready[A].update({v: object() for v in range(300)})
        assert receiver._dynamic_ready_max() == 256      # fixed, whatever is held
    finally:
        receiver.close()


def test_priority_prepares_are_bounded_by_their_own_fixed_slots(monkeypatch):
    monkeypatch.setenv("MESH_STATE_READY_MAX", "4")
    monkeypatch.setenv("MESH_STATE_PRIORITY_SLOTS", "2")
    receiver = _plain_receiver()
    submitted = []
    try:
        receiver.priority_keys = {A}
        receiver._priority_left = 8
        monkeypatch.setattr(receiver, "_submit_one",
                            lambda artifact, requeue_on_refuse=True: submitted.append(artifact) or True)
        monkeypatch.setattr(receiver, "_take_submittable",
                            lambda n, only_keys=None: [object() for _ in range(n)] if only_keys else [])
        receiver._queued.append(_artifact(key=A, source=100, activation=104, payload=b"x"))
        receiver._submit_queued_inner([])
        assert len(submitted) == 2                       # P slots, not the per-poll 8
        receiver._ready[A][1] = object()                 # one own state outstanding
        submitted.clear()
        receiver._submit_queued_inner([])
        assert len(submitted) == 1
    finally:
        receiver.close()


def test_coalesced_members_pin_their_whole_batch_in_the_semaphore(monkeypatch):
    from mesh.runtime.async_expert_state import PreparedExpertState, _BatchPin

    receiver = _plain_receiver()
    try:
        pin = _BatchPin(16)
        survivor = PreparedExpertState(artifact=object(), value=object())
        object.__setattr__(survivor, "_batch_pin", pin)
        receiver._ready[A][1] = survivor                  # 15 of 16 already activated
        assert receiver._ready_occupancy() == 16          # the batch storage is still live
        other = PreparedExpertState(artifact=object(), value=object())
        object.__setattr__(other, "_batch_pin", pin)
        receiver._ready[B][1] = other                     # same batch: counted once
        receiver._ready[B][2] = PreparedExpertState(artifact=object(), value=object())
        assert receiver._ready_occupancy() == 17
        assert receiver._ready_occupancy({A}) == 16
    finally:
        receiver.close()


def test_resident_prepared_bytes_counts_only_ready_cuda_storage(monkeypatch):
    from mesh.runtime.async_expert_state import PreparedExpertState

    receiver = _plain_receiver()
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    try:
        batch = torch.zeros(1000, dtype=torch.uint8)
        a = PreparedExpertState(artifact=object(), value=types.SimpleNamespace(rows=batch[:10]))
        b = PreparedExpertState(artifact=object(), value=types.SimpleNamespace(rows=batch[10:20]))
        receiver._ready[A][1] = a
        receiver._ready[B][1] = b                      # views of ONE storage: counted once, in full
        receiver._inflight["x"] = object()             # in flight: not resident, counts zero
        assert receiver.resident_prepared_bytes() == 1000
    finally:
        monkeypatch.undo()
        receiver.close()


def test_invalidated_coalesced_result_is_released_before_readmission(monkeypatch):
    """Review r18: a drained coalesced result whose members were all
    invalidated must be unreachable once poll() has drained it."""
    receiver = _plain_receiver()
    refs = []
    try:
        storage = torch.zeros(4096, dtype=torch.uint8)
        refs.append(weakref.ref(storage))
        members = (_artifact(key=A, source=100, activation=104, payload=b"a"),
                   _artifact(key=B, source=100, activation=104, payload=b"b"))
        values = (types.SimpleNamespace(rows=storage[:10]), types.SimpleNamespace(rows=storage[10:20]))
        del storage
        receiver._inflight["batch"] = members
        for member in members:
            receiver._invalidated_ids.add(member.manifest.idempotency_key)
        drained = [types.SimpleNamespace(key="batch", value=values)]
        del values

        def transport_poll(completed_step):
            out = list(drained)
            drained.clear()            # the transport hands its results over
            return out, []

        monkeypatch.setattr(receiver.transport, "poll", transport_poll)
        seen_at_readmission = []
        real_submit = receiver._submit_queued

        def submit():
            seen_at_readmission.append(refs[0]() is None)
            return real_submit()

        monkeypatch.setattr(receiver, "_submit_queued", submit)
        with _gc_off():
            receiver.poll(completed_step=100)
            # first call precedes the drain; every post-drain readmission
            # must already see the discarded storage released
            assert seen_at_readmission[1:] and all(seen_at_readmission[1:]), seen_at_readmission
            assert refs[0]() is None
    finally:
        receiver.close()


@pytest.mark.parametrize("split", ["0", "1"])
def test_applied_coalesced_batch_is_released_before_post_apply_readmission(monkeypatch, split):
    """Review r19: after a whole coalesced batch is selected and applied, no
    selection/apply local may keep its storage alive at the post-apply
    _submit_queued (gc disabled)."""
    monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1")
    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", split)
    bank = _bank()
    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions, active_checksums=bank.checksums,
        prepare=lambda a: a.payload,
        apply=lambda p: bank.apply(types.SimpleNamespace(artifact=p.artifact, value=b"x")),
        apply_many=lambda batch: [bank.apply(types.SimpleNamespace(artifact=p.artifact, value=b"x")) for p in batch],
    )
    try:
        receiver.poll(completed_step=100)
        members = (_artifact(key=A, source=100, activation=104, payload=b"a"),
                   _artifact(key=B, source=100, activation=104, payload=b"b"))
        for m in members:
            assert receiver.stage(m)
        # replace whatever the transport produced with a hand-made coalesced batch
        for _ in range(200):
            receiver.poll(completed_step=101)
            if sum(len(v) for v in receiver._ready.values()) == 2:
                break
            time.sleep(0.001)
        storage = torch.zeros(4096, dtype=torch.uint8)
        ref = weakref.ref(storage)
        from mesh.runtime.async_expert_state import PreparedExpertState, _BatchPin

        pin = _BatchPin(2)
        for key, i in ((A, 0), (B, 1)):
            (version, old), = receiver._ready[key].items()
            new = PreparedExpertState(artifact=old.artifact, value=types.SimpleNamespace(rows=storage[i * 10:(i + 1) * 10]))
            object.__setattr__(new, "_batch_pin", pin)
            receiver._ready[key][version] = new
        del storage, new, old
        seen = []
        real_submit = receiver._submit_queued

        def submit():
            seen.append(ref() is None)
            return real_submit()

        monkeypatch.setattr(receiver, "_submit_queued", submit)
        with _gc_off():
            activated = receiver.poll(completed_step=104)
            assert len(activated) == 2
            assert seen and seen[-1], seen          # released at the post-apply readmission
    finally:
        receiver.close()


# --- owner handles: slots in use == live handles, released tensors dead -------


class _HandleLedger:
    def __init__(self, receiver, monkeypatch):
        self.handles = []      # weakrefs to handles
        self.tensors = []      # (handle weakref, tensor weakref)
        real = receiver._new_handle

        def new_handle(artifact, value, pin=None):
            handle = real(artifact, value, pin)
            self.handles.append(weakref.ref(handle))
            rows = getattr(value, "rows", None)
            if rows is not None:
                self.tensors.append((weakref.ref(handle), weakref.ref(rows)))
            return handle

        monkeypatch.setattr(receiver, "_new_handle", new_handle)
        self.receiver = receiver

    def check(self):
        live = [ref() for ref in self.handles]
        live = [h for h in live if h is not None and not h.released]
        pins, expected = set(), 0
        for handle in live:
            pin = handle._batch_pin
            if pin is None:
                expected += 1
            elif id(pin) not in pins:
                pins.add(id(pin))
                expected += pin.size
        assert self.receiver.slots_in_use() == expected, (self.receiver.slots_in_use(), expected)
        for handle_ref, tensor_ref in self.tensors:
            handle = handle_ref()
            if handle is None or handle.released:
                assert tensor_ref() is None, "a released handle's tensor is still reachable"
        return len(live)


@pytest.mark.parametrize("mode", ["inlock", "split", "cohort", "cohort_split"])
@pytest.mark.parametrize("apply_ok", [True, False])
def test_slots_equal_live_handles_and_released_tensors_die_on_every_path(monkeypatch, mode, apply_ok):
    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", "1" if mode in ("split", "cohort_split") else "0")
    monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1" if mode.startswith("cohort") else "0")
    bank = _bank()

    def prepare(artifact):
        return types.SimpleNamespace(payload=artifact.payload, rows=torch.zeros(2048))

    def apply(prepared):
        if not apply_ok:
            raise RuntimeError("device apply failed")
        bank.apply(types.SimpleNamespace(artifact=prepared.artifact, value=prepared.value.payload))

    def apply_many(batch):
        for prepared in batch:
            apply(prepared)

    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions, active_checksums=bank.checksums,
        prepare=prepare, apply=apply, apply_many=apply_many,
    )
    ledger = _HandleLedger(receiver, monkeypatch)
    try:
        with _gc_off():
            receiver.poll(completed_step=100)
            assert receiver.stage(_artifact(key=A, source=100, activation=104, payload=b"a1"))
            assert receiver.stage(_artifact(key=B, source=100, activation=104, payload=b"b1"))
            for _ in range(300):
                receiver.poll(completed_step=101)
                ledger.check()
                if len(ledger.handles) >= 2:
                    break
                time.sleep(0.001)
            # a superseded/stale discard: a version at or below the active one
            for step in (104, 105, 106):
                for _ in range(50):
                    receiver.poll(completed_step=step)
                    ledger.check()
                    time.sleep(0.001)
            ledger.check()
            receiver.close()                      # shutdown releases the rest
            assert ledger.check() == 0
            assert receiver.slots_in_use() == 0
    finally:
        receiver.close()


def test_discard_by_invalidation_releases_handles(monkeypatch):
    receiver = _plain_receiver()
    ledger = _HandleLedger(receiver, monkeypatch)
    try:
        with _gc_off():
            art = _artifact(key=A, source=100, activation=104, payload=b"a")
            h = receiver._new_handle(art, types.SimpleNamespace(rows=torch.zeros(64)))
            receiver._ready[A][1] = h
            del h
            assert ledger.check() == 1
            receiver._invalidate_patch_tail(A)    # discard path
            assert ledger.check() == 0
    finally:
        receiver.close()


def test_handle_release_is_idempotent_and_value_use_after_release_raises():
    from mesh.runtime.async_expert_state import PreparedExpertState

    calls = []
    h = PreparedExpertState(artifact=object(), value=torch.zeros(4), on_release=calls.append)
    h.release()
    h.release()
    assert calls == [h] and h.released
    with pytest.raises(RuntimeError, match="after release"):
        h.value


@pytest.mark.parametrize("split", ["0", "1"])
def test_coalesced_batch_holds_its_slots_until_the_last_member_releases(monkeypatch, split):
    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", split)
    monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1")
    monkeypatch.setenv("MESH_STATE_PREPARE_COALESCE", "2")
    bank = _bank()
    storages = []

    def prepare_many(group):
        storage = torch.zeros(4096)
        storages.append(weakref.ref(storage))
        return tuple(types.SimpleNamespace(payload=a.payload, rows=storage[i * 8:(i + 1) * 8])
                     for i, a in enumerate(group))

    def apply_many(batch):
        for p in batch:
            bank.apply(types.SimpleNamespace(artifact=p.artifact, value=p.value.payload))

    receiver = AsyncExpertStateReceiver(
        active_versions=bank.versions, active_checksums=bank.checksums,
        prepare=lambda a: types.SimpleNamespace(payload=a.payload, rows=torch.zeros(8)),
        prepare_many=prepare_many,
        apply=lambda p: bank.apply(types.SimpleNamespace(artifact=p.artifact, value=p.value.payload)),
        apply_many=apply_many,
    )
    ledger = _HandleLedger(receiver, monkeypatch)
    try:
        with _gc_off():
            _stage_both_ready(receiver)
            ledger.check()
            assert storages, "the coalesced prepare path did not run"
            assert receiver.slots_in_use() == 2
            seen = _drive(receiver, 104, 2)
            assert sorted(m.key for m in seen) == [A, B]
            assert ledger.check() == 0 and receiver.slots_in_use() == 0
            assert all(ref() is None for ref in storages)
    finally:
        receiver.close()


def test_partial_coalesced_build_failure_releases_created_handles(monkeypatch):
    """Review r21: a failure mid-build of a coalesced result must not leak the
    slots of the handles already created."""
    receiver = _plain_receiver()
    try:
        members = (_artifact(key=A, source=100, activation=104, payload=b"a"),
                   _artifact(key=B, source=100, activation=104, payload=b"b"))
        receiver._inflight["batch"] = members
        real = receiver._new_handle
        calls = {"n": 0}

        def flaky(artifact, value, pin=None):
            calls["n"] += 1
            if calls["n"] == 2:
                raise MemoryError("handle allocation")
            return real(artifact, value, pin)

        monkeypatch.setattr(receiver, "_new_handle", flaky)
        drained = [types.SimpleNamespace(key="batch", value=(types.SimpleNamespace(), types.SimpleNamespace()))]
        def transport_poll(completed_step):
            out = list(drained)
            drained.clear()
            return out, []

        monkeypatch.setattr(receiver.transport, "poll", transport_poll)
        receiver.poll(completed_step=100)
        assert calls["n"] == 2
        assert receiver.slots_in_use() == 0
        assert receiver.metrics()["prepare_result_allocation_failures"] == 1.0
    finally:
        receiver.close()


def test_failed_ready_handoff_releases_untransferred_handles(monkeypatch):
    """Review r22: a failure on the second insertion into `_ready` must release
    the handles that never reached it (the first stays owned by `_ready`)."""
    receiver = _plain_receiver()
    try:
        members = (_artifact(key=A, source=100, activation=104, payload=b"a"),
                   _artifact(key=B, source=100, activation=104, payload=b"b"))
        receiver._inflight["batch"] = members
        drained = [types.SimpleNamespace(key="batch", value=(types.SimpleNamespace(), types.SimpleNamespace()))]

        def transport_poll(completed_step):
            out = list(drained)
            drained.clear()
            return out, []

        monkeypatch.setattr(receiver.transport, "poll", transport_poll)
        from mesh.runtime.async_expert_state import _HandleDict

        real_set = _HandleDict.__setitem__
        calls = {"n": 0}

        def flaky_set(self, version, value):
            calls["n"] += 1
            if calls["n"] == 2:
                raise MemoryError("dict growth")
            return real_set(self, version, value)

        monkeypatch.setattr(_HandleDict, "__setitem__", flaky_set)
        receiver.poll(completed_step=100)
        monkeypatch.undo()
        assert sum(len(v) for v in receiver._ready.values()) == 1
        # the batch pin still holds 2 slots for the one live member (shared storage)
        assert receiver.slots_in_use() == 2
        requeued = [a.manifest.key for a in receiver._queued] + [
            m.manifest.key
            for entry in receiver._inflight.values()
            for m in (entry if isinstance(entry, tuple) else (entry,))
        ]
        assert B in requeued                       # requeued (and possibly resubmitted)
        assert receiver.metrics()["prepare_result_transfer_failures"] == 1.0
        for versions in receiver._ready.values():
            versions.clear()
        assert receiver.slots_in_use() == 0
    finally:
        receiver.close()
