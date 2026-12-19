"""T1a: the capture side-stream scope's CPU-side contract.

The CUDA behavior (E1/E2 event fencing, side-stream enqueue) can only run on
a GPU box; what MUST hold everywhere is that the scope is inert exactly when
it cannot be safe: no stream (CPU deployment) or the kill switch. An inert
scope must touch no CUDA API at all -- on a CUDA-less box any Event/stream
call would raise, and on a CUDA box an un-fenced partial path would be the
torn-snapshot hazard the scope exists to prevent.
"""

from __future__ import annotations

from types import SimpleNamespace

from mesh.model.federated_relora_controller import FederatedReLoRAAsyncController


def _scope(stream):
    holder = SimpleNamespace(_evidence_prepare_stream=stream)
    return FederatedReLoRAAsyncController._capture_stream_scope(holder)


def test_scope_is_inert_without_a_stream(monkeypatch) -> None:
    monkeypatch.delenv(
        "MESH_FEDERATED_RELORA_CAPTURE_SIDESTREAM", raising=False
    )
    with _scope(None):
        pass  # no CUDA calls; would raise on a CUDA-less box otherwise


def test_kill_switch_bypasses_the_stream(monkeypatch) -> None:
    monkeypatch.setenv("MESH_FEDERATED_RELORA_CAPTURE_SIDESTREAM", "0")

    class _Boom:
        def wait_event(self, _event):  # pragma: no cover - must not run
            raise AssertionError("kill switch must bypass all stream calls")

    with _scope(_Boom()):
        pass


def test_enabled_scope_orders_via_events_when_stream_present(monkeypatch):
    """With a (fake) stream and the flag on, the scope must record E1 on the
    current stream, make the side stream wait it, run the body on the side
    stream, then fence the default stream on E2 -- in that order."""
    calls: list[str] = []

    class _FakeEvent:
        def __init__(self) -> None:
            calls.append("event")

        def record(self, stream=None) -> None:
            calls.append(f"record:{getattr(stream, 'tag', 'default')}")

    class _FakeStream:
        tag = "side"

        def wait_event(self, _event) -> None:
            calls.append("side.wait_e1")

    class _FakeDefault:
        tag = "default"

        def wait_event(self, _event) -> None:
            calls.append("default.wait_e2")

    class _StreamCtx:
        def __init__(self, stream) -> None:
            calls.append("enter_stream_ctx")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            calls.append("exit_stream_ctx")
            return False

    monkeypatch.delenv(
        "MESH_FEDERATED_RELORA_CAPTURE_SIDESTREAM", raising=False
    )
    import mesh.model.federated_relora_controller as mod

    fake_default = _FakeDefault()
    monkeypatch.setattr(
        mod.torch.cuda, "Event", _FakeEvent, raising=False
    )
    monkeypatch.setattr(
        mod.torch.cuda,
        "current_stream",
        lambda *a, **k: fake_default,
        raising=False,
    )
    monkeypatch.setattr(mod.torch.cuda, "stream", _StreamCtx, raising=False)

    with _scope(_FakeStream()):
        calls.append("body")

    assert calls == [
        "event",              # E1
        "record:default",     # E1 on the default stream
        "side.wait_e1",       # side stream ordered after prior writes
        "enter_stream_ctx",
        "body",
        "exit_stream_ctx",
        "event",              # E2
        "record:side",        # E2 on the side stream
        "default.wait_e2",    # next default-stream writes fenced on packs
    ]
