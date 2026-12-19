"""Regression tests for legacy_home inc>1 TRAINING rejoin without a local checkpoint.

When a legacy_home participant restarts at incarnation > 1 while the run is
already in ``run_status == 'TRAINING'`` before its first periodic local
checkpoint has been written (``local_resumed=False``), ``NativeBootstrap``
must attach via ``OpeningObserve`` + ``hydrate_legacy_home`` rather than
re-entering genesis ``NativeBootstrap`` opening (which refuses ``inc > 1``
with ``REFUSED_AUTH: native owner requires its live one-rank member allocation``).
"""
from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from mesh.control import schema as S
from mesh.control import trunk_authority as ta
from mesh.node_supervisor.benchmark import Progress
from mesh.runtime.fleet_native_bootstrap import NativeBootstrap
from mesh.runtime.fleet_native_drain import NativeOwnerService
from mesh.runtime.fleet_native_hydration import supervisor_hydrate
from mesh.runtime.owner_assignment import BlockAssignment, BlockGeometry
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


def _legacy_run() -> dict:
    return {
        "v": 2,
        "run_id": "a" * 32,
        "run_genesis_id": "b" * 32,
        "lineage_id": "c" * 32,
        "execution_profile": "production",
        "timing": {"T_ready": 60_000, "T_open_max": 500, "T_coll": 60_000},
        "trunk_authority": "legacy_home",
        "native_owner_layout": S.NATIVE_OWNER_LAYOUT_V2,
        "native_initialization": {"v": 3},
        "legacy_trunk_home": ta.lambda_profile_policy(
            run_id="a" * 32,
            relays=["127.0.0.1:10001"],
            home_map=",".join(f"{i}=127.0.0.1:10001" for i in range(24)),
        ),
    }


def _assignment_bytes(run: dict, pid: str) -> bytes:
    geom = BlockGeometry(
        slots=((0, 0, 0), (1, 0, 1)),
        rank_count=1,
        record_version=2,
    )
    own_rows = [
        {"v": 1, "block": 0, "holder_pid": pid, "holder_inc": 1, "term": 1, "state": "ACTIVE", "replicas": []},
        {"v": 1, "block": 1, "holder_pid": "2" * 64, "holder_inc": 1, "term": 1, "state": "ACTIVE", "replicas": []},
    ]
    composers = {(pid, 1): (0,), ("2" * 64, 1): (1,)}
    assignment = BlockAssignment.create(
        binding=S.binding_of(run),
        revision=10,
        geometry=geom,
        own_rows=own_rows,
        composers=composers,
    )
    return assignment.to_bytes()


class _FakeBackend:
    def __init__(self, steps: int = 0, tokens: int = 0):
        self._steps = steps
        self._tokens = tokens
        self.discarded = False

    def health(self):
        return {"optimizer_steps": self._steps, "phase": "ready", "tainted": False, "fault": None}

    def progress(self):
        return Progress(self._tokens, 1)

    def discard(self):
        self.discarded = True


def test_legacy_home_inc2_cold_rejoin_attaches_via_opening_observe(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(S.RUN_OBJECTS, "encode", lambda obj: b"ro-cbor")
    run = _legacy_run()
    pid = "1" * 64
    source_cid = ids.cid(b"native-source-v1")
    head_cid = ids.cid(b"head-v2")
    assign_raw = _assignment_bytes(run, pid)
    cancel = threading.Event()
    calls = []

    class _Client:
        def __init__(self):
            self.endpoint = SimpleNamespace(cancel=cancel)

        def request(self, op, body, deadline=None):
            calls.append((op, body))
            if op == "OpeningObserve":
                return {
                    "run_status": "TRAINING",
                    "run_object": run,
                    "participant_id": pid,
                    "incarnation": 2,
                    "assignment": assign_raw,
                }
            if op == "NativeReport":
                return {}
            if op == "NativeHydrate":
                from mesh.runtime.fleet_native_hydration import rank_digest
                return {"source_head_cid": head_cid, "rank_digest": rank_digest(body)}
            raise DynError(D.REFUSED_AUTH, f"unexpected op {op}")

    inputs = SimpleNamespace(
        run_object=run,
        participant_id=pid,
        incarnation=2,
        fence_source=lambda: None,
        clock_source=lambda: 123456,
    )
    boot = NativeBootstrap(
        SimpleNamespace(client=_Client()),
        inputs,
        source_cid,
        tmp_path / "grant-inc2.sqlite",
        local_resumed=False,
    )

    backend = _FakeBackend(steps=0, tokens=0)

    def _factory():
        # Restore-scoped permission must succeed during attach() while _active is True
        assert boot.permission() == 123456
        return backend

    attached = boot.attach(_factory)
    assert attached is backend
    assert not backend.discarded
    ops = [op for op, _ in calls]
    assert ops == ["OpeningObserve", "NativeReport", "NativeHydrate"]
    hydrate_body = calls[2][1]
    assert hydrate_body["mode"] == "legacy_home"
    assert hydrate_body["local_resumed"] is False
    assert hydrate_body["steps"] == 0
    assert hydrate_body["tokens"] == 0
    assert hydrate_body["records"] == {}
    assert hydrate_body["block"] == 0


def test_legacy_home_inc2_cold_rejoin_refuses_opening_and_nonzero_steps(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(S.RUN_OBJECTS, "encode", lambda obj: b"ro-cbor")
    run = _legacy_run()
    pid = "1" * 64
    source_cid = ids.cid(b"native-source-v1")
    assign_raw = _assignment_bytes(run, pid)
    cancel = threading.Event()

    class _OpeningClient:
        def __init__(self, status: str):
            self.status = status
            self.endpoint = SimpleNamespace(cancel=cancel)

        def request(self, op, body, deadline=None):
            if op == "OpeningObserve":
                return {
                    "run_status": self.status,
                    "run_object": run,
                    "participant_id": pid,
                    "incarnation": 2,
                    "assignment": assign_raw,
                }
            raise AssertionError(f"unexpected op {op}")

    inputs = SimpleNamespace(
        run_object=run,
        participant_id=pid,
        incarnation=2,
        fence_source=lambda: None,
        clock_source=lambda: 123456,
    )
    boot_open = NativeBootstrap(
        SimpleNamespace(client=_OpeningClient("OPENING")),
        inputs,
        source_cid,
        tmp_path / "s1",
        local_resumed=False,
    )
    with pytest.raises(DynError) as exc1:
        boot_open.attach(lambda: _FakeBackend(0, 0))
    assert exc1.value.status == D.REFUSED_STATE

    boot_nonzero = NativeBootstrap(
        SimpleNamespace(client=_OpeningClient("TRAINING")),
        inputs,
        source_cid,
        tmp_path / "s2",
        local_resumed=False,
    )
    with pytest.raises(DynError) as exc2:
        boot_nonzero.attach(lambda: _FakeBackend(steps=5, tokens=100))
    assert exc2.value.status == D.REFUSED_PREDECESSOR


def test_supervisor_hydrate_legacy_cold_rejoin_inc2_vs_inc1():
    run = _legacy_run()
    run_cid = ids.cid(b"run-obj")
    head_cid = ids.cid(b"head-v2")
    source_cid = ids.cid(b"src")
    cancel = threading.Event()

    def _make_fleet(inc: int):
        gate = SimpleNamespace(learner_hydrated=False, hydration_channel=None)

        class _Wire:
            def scope(self, **kw):
                class _Ctx:
                    def __enter__(self_inner):
                        return None
                    def __exit__(self_inner, *a):
                        return False
                return _Ctx()

        class _Learner:
            def __init__(self):
                self.run_object = run
                self.run_object_cid = run_cid
                self.inc = inc
                self.gate = gate
                self._wire = _Wire()

            def hydrate_learner(self, scoped_fn, *, deadline, cancel, confirm_install):
                digest, hcid = scoped_fn(0, {"run_object": run, "run_object_cid": run_cid, "head_cid": head_cid})
                proof = SimpleNamespace(run_object_cid=run_cid, rank_digests=(digest,), head_cid=hcid)
                confirm_install(proof)
                return proof

        class _Cut:
            def __init__(self):
                self.budget = SimpleNamespace(deadline=1e18)
            def policy(self):
                return SimpleNamespace(value={"run_status": "TRAINING"})
            def _participant_fences(self):
                return None
            def _check_current(self):
                return None

        return SimpleNamespace(
            learner=_Learner(),
            journal=SimpleNamespace(same_boot=True, lock=threading.Lock()),
            reads=SimpleNamespace(cut=lambda **kw: _Cut()),
            _opening_snapshot=lambda **kw: {"run_status": "TRAINING", "proof": b"valid-proof"},
            native_owner_readback=None,
            native_faa_receiver=None,
        )

    body = {
        "mode": "legacy_home",
        "source": source_cid,
        "block": 0,
        "steps": 0,
        "tokens": 0,
        "local_resumed": False,
        "records": {},
    }

    # inc == 1 MUST still reject empty records (genesis opening requires FAA records)
    with pytest.raises(DynError) as exc_inc1:
        supervisor_hydrate(_make_fleet(1), body, deadline=1e18, cancel=cancel)
    assert exc_inc1.value.status == D.REFUSED_BINDING

    # inc == 2 cold rejoin in TRAINING MUST succeed with steps=0, tokens=0, records={}
    reply = supervisor_hydrate(_make_fleet(2), body, deadline=1e18, cancel=cancel)
    assert reply["source_head_cid"] == head_cid

    # inc == 2 cold rejoin with nonzero steps MUST still fail closed
    bad_body = dict(body, steps=3)
    with pytest.raises(DynError) as exc_bad:
        supervisor_hydrate(_make_fleet(2), bad_body, deadline=1e18, cancel=cancel)
    assert exc_bad.value.status == D.REFUSED_BINDING


def test_native_owner_service_skips_genesis_installs_on_legacy_cold_rejoin(tmp_path: Path):
    run = _legacy_run()
    run["native_faa_seed"] = {"v": 2}
    inputs = SimpleNamespace(run_object=run, participant_id="1" * 64, incarnation=2)
    boot = NativeBootstrap(SimpleNamespace(client=SimpleNamespace()), inputs, ids.cid(b"s"), tmp_path / "s", local_resumed=False)
    assert boot.legacy_training_rejoin is True

    svc = object.__new__(NativeOwnerService)
    svc.bootstrap = boot
    svc.fleet = SimpleNamespace(run=run)
    svc.handoffs = SimpleNamespace(workflows={})
    svc.sender = None
    called = []
    svc.installs = lambda ex: called.append("installs") or True

    assert svc.training(SimpleNamespace(inputs=inputs, _numerical=None), skip_owner_service=True) is False
    assert called == []
