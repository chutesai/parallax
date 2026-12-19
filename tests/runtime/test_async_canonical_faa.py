from __future__ import annotations

import threading
import time
import torch

from mesh.runtime.async_canonical_faa import AsyncCanonicalFAA


def test_canonical_faa_freezes_private_step_and_replays_completed_epoch() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2))
    release = threading.Event()
    done = threading.Event()
    replayed: list[tuple[str, torch.Tensor, tuple[int, ...]]] = []

    def reducer(local_sums, event_count, _epoch, _step):
        release.wait()
        done.set()
        return (
            {name: value / event_count for name, value in local_sums.items()},
            8,
            {"codec_cos": 1.0},
        )

    def replay(name, target, gradient, steps):
        replayed.append((name, gradient.clone(), steps))
        target.add_(gradient, alpha=-float(len(steps)))

    epochs: list[int] = []
    channel = AsyncCanonicalFAA(
        "latent",
        parameters={"latent": parameter},
        reducer=reducer,
        replay=replay,
        on_epoch_applied=epochs.append,
    )
    parameter.grad = torch.tensor([2.0, 4.0])
    channel.accumulate(completed_step=1)
    assert parameter.grad is None
    parameter.grad = torch.tensor([4.0, 6.0])
    channel.accumulate(completed_step=2)
    assert channel.submit(completed_step=2, deadline_step=4)

    release.set()
    assert done.wait(timeout=1)
    for _ in range(1000):
        if channel.transport.all_pending_done():
            break
        time.sleep(0.001)
    else:
        raise AssertionError("canonical transport did not finish")
    result = channel.poll_and_apply(completed_step=3)
    assert result is not None
    torch.testing.assert_close(parameter, torch.tensor([-6.0, -10.0]))
    assert replayed[0][2] == (1, 2)
    torch.testing.assert_close(replayed[0][1], torch.tensor([3.0, 5.0]))
    assert epochs == [1]
    assert channel.metrics()["mean_stale_events_at_apply"] == 0
    channel.close()


def test_canonical_faa_replays_family_per_parameter_and_reports_one_norm() -> None:
    # (2026-08-23 burn-down) replay_many= was removed with the GDN2 sync
    # redesign; replay= is now invoked once per parameter with
    # (name, target, gradient, steps) while the family still reports a
    # single combined gradient norm.
    parameters = {
        "a": torch.nn.Parameter(torch.zeros(2)),
        "b": torch.nn.Parameter(torch.zeros(3)),
    }
    calls: list[tuple[str, torch.Tensor, tuple[int, ...]]] = []

    def reducer(local_sums, event_count, _epoch, _step):
        return (
            {name: value / event_count for name, value in local_sums.items()},
            20,
            {},
        )

    def replay(name, target, gradient, steps):
        calls.append((name, gradient.detach().clone(), steps))
        target.add_(gradient, alpha=-float(len(steps)))

    channel = AsyncCanonicalFAA(
        "batched",
        parameters=parameters,
        reducer=reducer,
        replay=replay,
    )
    parameters["a"].grad = torch.tensor([3.0, 4.0])
    parameters["b"].grad = torch.tensor([0.0, 0.0, 12.0])
    channel.accumulate(completed_step=1)
    assert channel.submit(completed_step=1, deadline_step=2)
    for _ in range(1000):
        if channel.transport.all_pending_done():
            break
        time.sleep(0.001)
    result = channel.poll_and_apply(completed_step=2)
    assert result is not None
    assert [name for name, _gradient, _steps in calls] == ["a", "b"]
    assert all(steps == (1,) for _name, _gradient, steps in calls)
    assert channel.last_apply_metrics["mean_grad_norm"] == 13.0
    torch.testing.assert_close(parameters["a"], torch.tensor([-3.0, -4.0]))
    torch.testing.assert_close(parameters["b"], torch.tensor([0.0, 0.0, -12.0]))
    channel.close()


def test_canonical_faa_carries_epoch_when_transport_is_busy() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    release = threading.Event()
    done = threading.Event()

    def reducer(local_sums, event_count, _epoch, _step):
        release.wait()
        done.set()
        return (
            {name: value / event_count for name, value in local_sums.items()},
            1,
            {},
        )

    channel = AsyncCanonicalFAA(
        "router",
        parameters={"router": parameter},
        reducer=reducer,
        replay=lambda *_args: None,
        allow_stale_events_at_apply=True,
    )
    parameter.grad = torch.ones(1)
    channel.accumulate(completed_step=1)
    assert channel.submit(completed_step=1, deadline_step=2)
    parameter.grad = torch.ones(1)
    channel.accumulate(completed_step=2)
    assert not channel.submit(completed_step=2, deadline_step=3)
    assert channel.metrics()["active_count"] == 1
    release.set()
    assert done.wait(timeout=1)
    for _ in range(1000):
        if channel.transport.all_pending_done():
            break
        time.sleep(0.001)
    else:
        raise AssertionError("canonical transport did not finish")
    result = channel.poll_and_apply(completed_step=2)
    assert result is not None
    assert channel.metrics()["active_count"] == 1
    assert channel.metrics()["mean_stale_events_at_apply"] == 1
    channel.close()


def test_canonical_faa_waits_briefly_at_exact_activation_boundary() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    release = threading.Event()

    def reducer(local_sums, event_count, _epoch, _step):
        release.wait()
        return (
            {name: value / event_count for name, value in local_sums.items()},
            1,
            {},
        )

    channel = AsyncCanonicalFAA(
        "router",
        parameters={"router": parameter},
        reducer=reducer,
        replay=lambda _name, target, gradient, _steps: target.add_(gradient),
        activation_boundary_wait_ms=100.0,
    )
    parameter.grad = torch.ones(1)
    channel.accumulate(completed_step=1)
    assert channel.submit(completed_step=1, deadline_step=2)
    timer = threading.Timer(0.005, release.set)
    timer.start()
    try:
        assert channel.poll_and_apply(completed_step=2) is not None
    finally:
        timer.join()
        channel.close()
    assert parameter.item() == 1.0
    metrics = channel.metrics()
    assert metrics["activation_boundary_waits"] == 1.0
    assert metrics["activation_boundary_wait_ms"] >= 0.0
