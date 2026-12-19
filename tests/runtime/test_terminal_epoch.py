from concurrent.futures import ThreadPoolExecutor
import time

import pytest

from mesh.runtime.terminal_epoch import TerminalEpochError, TerminalEpochPump


def test_common_epochs_wait_for_all_ranks_and_bound_disk(tmp_path):
    pumps = [TerminalEpochPump(tmp_path, r, 2, timeout_s=3, poll_s=.001) for r in range(2)]
    commands = []

    def run(rank):
        for epoch in range(6):
            if rank == 1 and epoch == 0:
                time.sleep(.03)

            def command():
                assert (tmp_path / f"epoch-{epoch:08d}" / "ready-1.json").exists()
                commands.append(epoch)
                return {"action": "inspect", "payload": {"assignment": epoch}}

            cmd, rows = pumps[rank].cycle(command, {"inspect": lambda p: {"rank": rank, **p}})
            assert cmd["payload"]["assignment"] == epoch
            assert rows == [{"rank": 0, "assignment": epoch}, {"rank": 1, "assignment": epoch}]

    with ThreadPoolExecutor(2) as executor:
        list(executor.map(run, range(2)))
    assert commands == list(range(6))
    assert len(list(tmp_path.glob("epoch-*"))) == 2
    with pytest.raises(TerminalEpochError, match="immutable record conflict"):
        TerminalEpochPump(tmp_path, 0, 2)


def test_handler_failure_releases_peer_filesystem_wait(tmp_path):
    pumps = [TerminalEpochPump(tmp_path, r, 2, timeout_s=2, poll_s=.001) for r in range(2)]

    def run(rank):
        def handler(payload):
            from mesh.runtime.terminal_epoch import FilesystemBroadcast
            if rank == 0:
                raise RuntimeError("master hydration failed")
            bus = FilesystemBroadcast(pumps[rank].active_epoch / "promotion", rank, 2,
                                      timeout_s=2, poll_s=.001, abort_directory=pumps[rank].active_epoch)
            return bus.broadcast_bytes(None)

        with pytest.raises(TerminalEpochError, match="master hydration failed"):
            pumps[rank].cycle(lambda: {"action": "promote"}, {"promote": handler})

    with ThreadPoolExecutor(2) as executor:
        list(executor.map(run, range(2)))


def test_missing_rank_never_runs_wan_or_claims_completion(tmp_path):
    pump = TerminalEpochPump(tmp_path, 0, 2, timeout_s=.02, poll_s=.001)
    calls = []
    with pytest.raises(TerminalEpochError, match="rendezvous timed out"):
        pump.cycle(lambda: calls.append(True), {})
    assert calls == []


def test_leader_rpc_failure_is_common_epoch_failure(tmp_path):
    pumps = [TerminalEpochPump(tmp_path, r, 2, timeout_s=2, poll_s=.001) for r in range(2)]

    def command():
        raise ConnectionError("assignment unavailable")

    def run(rank):
        with pytest.raises(TerminalEpochError, match="assignment unavailable"):
            pumps[rank].cycle(command, {})

    with ThreadPoolExecutor(2) as executor:
        list(executor.map(run, range(2)))


def test_storage_exhaustion_retries_same_epoch_without_skipping(tmp_path, monkeypatch):
    import errno
    import mesh.runtime.terminal_epoch as module
    original = module._put_once
    failed = set()
    attempts = []

    def flaky(path, data):
        attempts.append((str(path), bytes(data)))
        if path.name in {"rank-0.json", "ready-0.json", "command.json", "result-0.json"} and path not in failed:
            failed.add(path)
            raise OSError(errno.ENOSPC, "disk full")
        return original(path, data)

    monkeypatch.setattr(module, "_put_once", flaky)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    pump = TerminalEpochPump(tmp_path, 0, 1, timeout_s=0)
    command, rows = pump.cycle(lambda: {"action": "capture"}, {"capture": lambda _: "saved"})
    assert command["action"] == "capture" and rows == ["saved"]
    assert pump.epoch == 1 and len(failed) == 4
    for path in failed:
        writes = [data for name, data in attempts if name == str(path)]
        assert len(writes) == 2 and writes[0] == writes[1]
