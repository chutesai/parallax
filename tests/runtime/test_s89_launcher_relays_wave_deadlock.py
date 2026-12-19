"""Failing-first test for launch_common.py `relays` multi-wave genesis deadlock (R > 3).

When R > 3 relays start on one host via `launch_common.py relays`, `launch_waves`
starts voters [0,1,2] first and non-voters [3..R-1] in subsequent waves. Because
genesis `initial_sessions` requires ALL R initial relays to register their
`initial-session/<peer>` rows before the first signed head is published and before
ANY relay binds its `pxp2p` discovery port (`dport`), waiting for `dport` INSIDE
each wave deadlocks Wave 1 forever waiting for Wave 2 relays that have not been
spawned yet.

The launcher must wait only for backbone gRPC (`bport`) per wave so all R relays
spawn and write their `initial-session` rows, and wait for `pxp2p` (`dport`) only
AFTER all waves have been spawned.
"""
from __future__ import annotations

from pathlib import Path


def test_launch_common_relays_waits_for_pxp2p_after_all_waves_spawned():
    lc_path = Path(__file__).resolve().parents[2] / "ops" / "launch" / "fine3" / "launch_common.py"
    src = lc_path.read_text(encoding="utf-8")
    start = src.index("for wave in launch_waves:")
    end = src.index("if relay_index is not None:", start)
    block = src[start:end]

    # Neither bport nor dport readiness waits may run inside `for wave in launch_waves:`:
    # run_backbone binds both only after genesis head bootstrap completes (which requires
    # all R initial relays to register their initial-session rows). Both waits must run
    # in the post-wave loop over `relay_procs`.
    assert "for index, proc, bind_ip, bport, dport, _ in wave_procs:" not in block
    assert "for index, proc, bind_ip, bport, dport, _ in relay_procs:" in block
    all_wait_idx = block.index("for index, proc, bind_ip, bport, dport, _ in relay_procs:")
    bport_wait_idx = block.index("_wait_tcp(bind_ip, bport,")
    pxp_wait_idx = block.index("_wait_tcp(bind_ip, dport,")
    assert all_wait_idx < bport_wait_idx < pxp_wait_idx
