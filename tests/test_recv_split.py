"""WS-B F7: receive split (MESH_STATE_RECV_SPLIT).

Flag off is byte-identical to history: one backbone poll thread decodes and
installs, and the receiver applies under its lock. Flag on splits the client
poll loop (network drain thread feeding a decode/install thread) and makes
the receiver run GPU applies outside its lock, so stage() from the decode
thread never waits behind a poll's worth of installs.
"""

from __future__ import annotations

import threading
import time

import pytest

from mesh.runtime.async_expert_state import (
    AsyncExpertStateReceiver,
    ExpertStateArtifact,
    ExpertStateKey,
)


def _artifact(
    key: ExpertStateKey,
    *,
    version: int = 1,
    update_id: str = "u1",
) -> ExpertStateArtifact:
    return ExpertStateArtifact.create(
        run_id="recv-split",
        membership_epoch=0,
        key=key,
        kind="keyframe",
        codec="test-codec",
        base_version=-1,
        new_version=version,
        update_id=update_id,
        source_step=1,
        activation_step=1,
        base_checksum="",
        new_checksum=f"chk{version}",
        payload=f"{key.wire_key}:{version}".encode(),
    )


def _receiver(apply_fn, *, keys, apply_many=None):
    return AsyncExpertStateReceiver(
        active_versions={key: 0 for key in keys},
        active_checksums={key: "chk0" for key in keys},
        prepare=lambda artifact: ("prepared", artifact.manifest.update_id),
        apply=apply_fn,
        apply_many=apply_many,
    )


def _poll_until_activated(receiver, *, expect: int, timeout_s: float = 10.0):
    activated: list = []
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and len(activated) < expect:
        activated.extend(receiver.poll(completed_step=5))
        time.sleep(0.01)
    return activated


@pytest.mark.parametrize("split", [False, True])
def test_apply_lock_discipline_matches_the_flag(monkeypatch, split) -> None:
    if split:
        monkeypatch.setenv("MESH_STATE_RECV_SPLIT", "1")
    else:
        monkeypatch.delenv("MESH_STATE_RECV_SPLIT", raising=False)

    keys = [ExpertStateKey(0, 0), ExpertStateKey(0, 1)]
    lock_owned: list[bool] = []
    applied: list[str] = []
    holder: dict = {}

    def apply_fn(prepared) -> None:
        lock_owned.append(holder["receiver"]._lock._is_owned())
        applied.append(prepared.artifact.manifest.key.wire_key)

    receiver = _receiver(apply_fn, keys=keys)
    holder["receiver"] = receiver
    try:
        assert receiver._recv_split is split
        for index, key in enumerate(keys):
            assert receiver.stage(_artifact(key, update_id=f"u{index}"))
        activated = _poll_until_activated(receiver, expect=2)
        assert len(activated) == 2
        # Selection order is the sorted key order either way.
        assert applied == [key.wire_key for key in keys]
        assert lock_owned == [not split, not split]
        assert receiver.active_versions == {key: 1 for key in keys}
        # Nothing left to do; a further poll is a no-op.
        assert receiver.poll(completed_step=6) == ()
    finally:
        receiver.close()


def test_split_cohort_apply_many_runs_outside_the_lock(monkeypatch) -> None:
    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", "1")
    monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1")
    keys = [ExpertStateKey(0, 0), ExpertStateKey(0, 1)]
    cohorts: list = []
    lock_owned: list[bool] = []
    holder: dict = {}

    def apply_many(batch) -> None:
        lock_owned.append(holder["receiver"]._lock._is_owned())
        cohorts.append(tuple(p.artifact.manifest.key for p in batch))

    receiver = _receiver(
        lambda prepared: pytest.fail("cohort mode must use apply_many"),
        keys=keys,
        apply_many=apply_many,
    )
    holder["receiver"] = receiver
    try:
        for index, key in enumerate(keys):
            assert receiver.stage(_artifact(key, update_id=f"u{index}"))
        activated = _poll_until_activated(receiver, expect=2)
        assert len(activated) == 2
        # Prepared artifacts may land across one or two polls; every apply
        # must go through apply_many, cover both keys, and hold no lock.
        applied_keys = [key for cohort in cohorts for key in cohort]
        assert sorted(applied_keys) == sorted(keys)
        assert lock_owned and all(owned is False for owned in lock_owned)
    finally:
        receiver.close()


def test_split_stage_is_not_blocked_by_a_long_apply(monkeypatch) -> None:
    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", "1")
    keys = [ExpertStateKey(0, 0), ExpertStateKey(0, 1)]
    in_apply = threading.Event()
    release_apply = threading.Event()

    def slow_apply(prepared) -> None:
        in_apply.set()
        assert release_apply.wait(timeout=10.0)

    receiver = _receiver(slow_apply, keys=keys)
    try:
        assert receiver.stage(_artifact(keys[0], update_id="u0"))
        poll_result: list = []

        def run_poll():
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and not poll_result:
                poll_result.extend(receiver.poll(completed_step=5))
                time.sleep(0.01)

        poller = threading.Thread(target=run_poll)
        poller.start()
        try:
            assert in_apply.wait(timeout=10.0)
            # The apply is mid-flight and the lock must be free: stage()
            # from the (simulated) decode thread returns immediately.
            started = time.monotonic()
            assert receiver.stage(_artifact(keys[1], update_id="u1"))
            elapsed = time.monotonic() - started
            assert elapsed < 1.0, f"stage blocked {elapsed:.2f}s behind apply"
        finally:
            release_apply.set()
            poller.join(timeout=10.0)
        assert poll_result
    finally:
        receiver.close()


def test_client_split_installs_on_the_decode_thread(monkeypatch) -> None:
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.client import BackboneExpertMesh
    from tests.runtime.test_backbone import Fleet

    for flag, expected_prefix in ((False, "backbone-poll"), (True, "backbone-decode")):
        if flag:
            monkeypatch.setenv("MESH_STATE_RECV_SPLIT", "1")
        else:
            monkeypatch.delenv("MESH_STATE_RECV_SPLIT", raising=False)
        fleet = Fleet(["solo"], world_size=2)
        try:
            sender = fleet.connect(0, "solo")
            receiver_conn = fleet.connect(1, "solo")
            artifact = _artifact(ExpertStateKey(0, 0))
            head = pb.Header(
                run_id="run", composer_id=0, dest_composer=1,
                idempotency_key=artifact.manifest.idempotency_key,
                kind="state", total_bytes=len(artifact.to_bytes()),
                dtype="opaque",
            )
            ack = sender.stub.Deliver(
                iter([pb.Frame(header=head, payload=artifact.to_bytes())]),
                timeout=30,
            )
            assert ack.accepted, ack.error

            installed = threading.Event()
            seen: dict = {}

            class StubController:
                def receive_state(self, received):
                    seen["thread"] = threading.current_thread().name
                    seen["manifest"] = received.manifest
                    installed.set()
                    return True

                def receive_evidence(self, worker_id, received):
                    return "ok"

            mesh = BackboneExpertMesh(
                receiver_conn, world_size=2, poll_wait_ms=200
            )
            mesh.attach_controller(StubController())
            try:
                assert installed.wait(timeout=15.0), f"flag={flag}"
                assert seen["manifest"] == artifact.manifest
                assert seen["thread"].startswith(expected_prefix), seen
            finally:
                mesh.close()
        finally:
            fleet.close()


def test_relora_spill_installs_when_decode_ram_is_full(monkeypatch) -> None:
    """CSRDA_FIREHOSE.md §3: Poll keeps pulling; overflow lands on disk."""
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone.client import BackboneExpertMesh
    from tests.runtime.test_backbone import Fleet

    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", "1")
    monkeypatch.setenv("MESH_PX_RELORA_HOSE_SPILL", "1")
    monkeypatch.setenv("MESH_STATE_RECV_SPLIT_MAX_BYTES", "1")

    fleet = Fleet(["solo"], world_size=2)
    try:
        sender = fleet.connect(0, "solo")
        receiver_conn = fleet.connect(1, "solo")
        artifacts = [
            _artifact(ExpertStateKey(0, 0), update_id="u0"),
            _artifact(ExpertStateKey(0, 1), update_id="u1"),
        ]
        for artifact in artifacts:
            payload = artifact.to_bytes()
            head = pb.Header(
                run_id="run", composer_id=0, dest_composer=1,
                idempotency_key=artifact.manifest.idempotency_key,
                kind="state", total_bytes=len(payload),
                dtype="opaque",
            )
            ack = sender.stub.Deliver(
                iter([pb.Frame(header=head, payload=payload)]),
                timeout=30,
            )
            assert ack.accepted, ack.error

        hold_first = threading.Event()
        installed: list = []
        done = threading.Event()

        class StubController:
            def receive_state(self, received):
                if not installed:
                    hold_first.wait(timeout=10.0)
                installed.append(received.manifest.update_id)
                if len(installed) >= 2:
                    done.set()
                return True

            def receive_evidence(self, worker_id, received):
                return "ok"

        mesh = BackboneExpertMesh(
            receiver_conn, world_size=2, poll_wait_ms=100
        )
        mesh.attach_controller(StubController())
        try:
            deadline = time.monotonic() + 10.0
            while (
                time.monotonic() < deadline
                and receiver_conn.metrics.get("relora_hose_spills", 0.0) < 1.0
            ):
                time.sleep(0.02)
            assert receiver_conn.metrics.get("relora_hose_spills", 0.0) >= 1.0
            hold_first.set()
            assert done.wait(timeout=10.0), installed
            assert sorted(installed) == ["u0", "u1"]
        finally:
            hold_first.set()
            mesh.close()
    finally:
        fleet.close()


# ------------------------------------------------- finding #4: rollback -----


def test_split_apply_failure_rolls_back_bookkeeping(monkeypatch) -> None:
    """A failed out-of-lock apply must not leave versions claiming install."""
    monkeypatch.setenv("MESH_STATE_RECV_SPLIT", "1")
    keys = [ExpertStateKey(0, 0), ExpertStateKey(0, 1)]
    failures = {"remaining": 1}

    def flaky_apply(prepared) -> None:
        if (
            prepared.artifact.manifest.key == keys[1]
            and failures["remaining"] > 0
        ):
            failures["remaining"] -= 1
            raise RuntimeError("simulated GPU apply failure")

    receiver = _receiver(flaky_apply, keys=keys)
    try:
        for index, key in enumerate(keys):
            assert receiver.stage(_artifact(key, update_id=f"u{index}"))
        # Poll until the failing apply has actually been attempted (the two
        # prepares may land in different polls).
        activated: list = []
        deadline = time.monotonic() + 10.0
        while (
            time.monotonic() < deadline
            and not receiver._metrics.get("apply_failures", 0.0)
        ):
            activated.extend(receiver.poll(completed_step=5))
            time.sleep(0.01)
        # Only the key whose apply landed may be reported activated.
        assert [m.key for m in activated] == [keys[0]]
        assert receiver.active_versions[keys[0]] == 1
        # The failed key rolled back to its pre-poll state and entered
        # repair (never bookkeeping that claims an install that never ran).
        assert receiver.active_versions[keys[1]] == 0
        assert receiver.active_checksums[keys[1]] == "chk0"
        assert keys[1] in receiver._repair_required
        assert receiver._metrics["apply_failures"] == 1.0
        # A keyframe re-roots the failed key, exactly like any repair.
        assert receiver.stage(
            _artifact(keys[1], version=2, update_id="repair")
        )
        repaired = _poll_until_activated(receiver, expect=1)
        assert [m.key for m in repaired] == [keys[1]]
        assert receiver.active_versions[keys[1]] == 2
        assert keys[1] not in receiver._repair_required
    finally:
        receiver.close()


def test_cohort_apply_many_failure_rolls_back_bookkeeping(monkeypatch) -> None:
    """Legacy in-lock cohort mode: apply_many failure rolls back every key."""
    monkeypatch.delenv("MESH_STATE_RECV_SPLIT", raising=False)
    monkeypatch.setenv("MESH_ACTIVATION_COHORT", "1")
    keys = [ExpertStateKey(0, 0), ExpertStateKey(0, 1)]
    failures = {"remaining": 1}

    def flaky_apply_many(batch) -> None:
        if failures["remaining"] > 0:
            failures["remaining"] -= 1
            raise RuntimeError("simulated cohort apply failure")

    receiver = _receiver(
        lambda prepared: pytest.fail("cohort mode must use apply_many"),
        keys=keys,
        apply_many=flaky_apply_many,
    )
    try:
        for index, key in enumerate(keys):
            assert receiver.stage(_artifact(key, update_id=f"u{index}"))
        deadline = time.monotonic() + 10.0
        stray: list = []
        while (
            time.monotonic() < deadline
            and not receiver._metrics.get("apply_failures", 0.0)
        ):
            stray.extend(receiver.poll(completed_step=5))
            time.sleep(0.01)
        # The failed cohort reports nothing activated and its keys revert.
        del stray  # timing decides how many healthy applies landed first
        failed_count = receiver._metrics["apply_failures"]
        assert failed_count >= 1.0
        repaired_keys = sorted(receiver._repair_required)
        assert len(repaired_keys) == int(failed_count)
        for key in repaired_keys:
            assert receiver.active_versions[key] == 0
        # Keyframes repair every key through the normal path.
        for index, key in enumerate(keys):
            assert receiver.stage(
                _artifact(key, version=2, update_id=f"repair{index}")
            )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not all(
            receiver.active_versions[key] == 2 for key in keys
        ):
            receiver.poll(completed_step=5)
            time.sleep(0.01)
        for key in keys:
            assert receiver.active_versions[key] == 2
            assert key not in receiver._repair_required
    finally:
        receiver.close()
