"""Single-source bootstrap timing & RPC budget derivation from measured bytes and rate.

All fine-3 launch timeouts (T_rank, T_coll, session_ttl, T_ready, T_open_max,
rpc_query_deadline_ms, rpc_submit_deadline_ms) derive from measured export size,
observed transfer/restore rate, fixed construct/readback/verify overhead, and an
explicit safety margin, while enforcing B3.4.5 ordering invariants:

    T_hb < T_hb_max < T_rank <= T_coll < session_ttl - T_reconnect
    T_open_max >= T_ready
"""
from __future__ import annotations

import math
from typing import Any

MIB = 1 << 20
DEFAULT_NETWORK_RATE_MIB_S = 25.0
DEFAULT_LOCAL_CACHE_RATE_MIB_S = 250.0
DEFAULT_MARGIN_FACTOR = 2.0


def compute_bootstrap_timing(
    *,
    export_bytes: int,
    rate_mib_s: float = DEFAULT_NETWORK_RATE_MIB_S,
    fixed_overhead_s: float = 120.0,
    margin_factor: float = DEFAULT_MARGIN_FACTOR,
    max_block_state_bytes: int = 0,
    t_hb_ms: int = 10_000,
    t_hb_max_ms: int = 30_000,
    t_reconnect_ms: int = 30_000,
    t_observe_ms: int = 120_000,
    min_rank_s: int = 1200,
    max_rpc_deadline_s: int = 540,
) -> dict[str, Any]:
    """Compute timing and RPC limit blocks from measured bytes, rate, and margin."""
    if export_bytes < 0:
        raise ValueError(f"export_bytes must be >= 0, got {export_bytes}")
    if rate_mib_s <= 0:
        raise ValueError(f"rate_mib_s must be > 0, got {rate_mib_s}")
    if fixed_overhead_s < 0:
        raise ValueError(f"fixed_overhead_s must be >= 0, got {fixed_overhead_s}")
    if margin_factor < 1.0:
        raise ValueError(f"margin_factor must be >= 1.0, got {margin_factor}")

    transfer_s = (export_bytes / float(MIB)) / float(rate_mib_s)
    expected_restore_s = transfer_s + float(fixed_overhead_s)
    t_rank_s = max(int(min_rank_s), int(math.ceil(expected_restore_s * float(margin_factor))))
    t_coll_s = t_rank_s
    # Keep session_ttl strictly above T_coll + T_reconnect with 5-minute headroom.
    session_ttl_s = t_coll_s + max(300, int(math.ceil(t_reconnect_ms / 1000.0)) + 60)
    t_ready_s = session_ttl_s
    t_open_max_s = t_ready_s + 300

    # Derive RPC deadlines from the largest staged block state transfer with 3x margin.
    # Floor at 120 s so N-row accumulated steps (~40 s) never trip an RPC deadline.
    block_transfer_s = (max(0, int(max_block_state_bytes)) / float(MIB)) / float(rate_mib_s)
    rpc_s = max(120, min(int(max_rpc_deadline_s), int(math.ceil((block_transfer_s + 30.0) * 3.0))))

    timing = {
        "T_hb": int(t_hb_ms),
        "T_hb_max": int(t_hb_max_ms),
        "T_rank": int(t_rank_s * 1000),
        "T_coll": int(t_coll_s * 1000),
        "session_ttl": int(session_ttl_s * 1000),
        "T_reconnect": int(t_reconnect_ms),
        "T_ready": int(t_ready_s * 1000),
        "T_open_max": int(t_open_max_s * 1000),
        "T_observe": int(t_observe_ms),
    }
    limits = {
        "rpc_query_deadline_ms": int(rpc_s * 1000),
        "rpc_submit_deadline_ms": int(rpc_s * 1000),
    }

    # Verify B3.4.5 invariants explicitly in one place.
    assert (
        timing["T_hb"]
        < timing["T_hb_max"]
        < timing["T_rank"]
        <= timing["T_coll"]
        < timing["session_ttl"] - timing["T_reconnect"]
    ), f"B3.4.5 timing invariant violated: {timing}"
    assert timing["T_open_max"] >= timing["T_ready"], f"T_open_max < T_ready: {timing}"

    return {
        "timing": timing,
        "limits": limits,
        "derivation": {
            "export_bytes": int(export_bytes),
            "rate_mib_s": float(rate_mib_s),
            "fixed_overhead_s": float(fixed_overhead_s),
            "margin_factor": float(margin_factor),
            "transfer_s": round(transfer_s, 2),
            "expected_restore_s": round(expected_restore_s, 2),
            "max_block_state_bytes": int(max_block_state_bytes),
        },
    }
