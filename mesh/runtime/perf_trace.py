"""Flag-gated event tracing for the sync stack (BOTTLENECKS.md v3, M2/M5/M6).

Design constraints, in order:
  1. OFF means off: when MESH_PERF_TRACE != 1 every hook is a single
     attribute check on a module global -- no allocation, no branching depth.
  2. Events carry correlation IDs so asynchronous work can be attributed to
     the step that issued it (Review round-2 finding #2: completion-counter
     deltas cannot).
  3. Bounded overhead: 1-in-N sampling per event KIND (not per event, so a
     sampled job keeps ALL its phases and remains reconstructible), buffered
     line writes, monotonic nanosecond clock.

Wire format: one JSON object per line in
  {MESH_PERF_TRACE_DIR}/trace_rank{RANK}.jsonl
  {"t": <ns monotonic>, "k": kind, "i": id, "p": phase, ...extras}

Metric/trace registry: TRACE_KINDS declares every kind with its phases and
the producing thread, satisfying the typed-contract requirement (round-2
finding #12). Consumers (miner v2) refuse unknown kinds.
"""

from __future__ import annotations

import json
import os
import threading
import time

TRACE_KINDS = {
    # kind: (phases, producer thread, notes)
    "pub_job": (
        ("enqueue", "start", "serialized", "sent", "acked", "failed"),
        "mesh-expert-state-publish",
        "one evidence/state publish job through DeferredTransport",
    ),
    "prep_job": (
        ("enqueue", "start", "finish"),
        "mesh-expert-state-prepare / evidence-prepare",
        "decode/encode job on a prepare worker",
    ),
    "prereduce_cohort": (
        ("scan_start", "scan_end", "build_start", "build_end", "shipped"),
        "training thread (until F1 moves it)",
        "leader node-row build; scan covers the spool pass",
    ),
    "csrda_frag": (
        ("submit", "coll_start", "coll_end", "wait_apply_start", "applied"),
        "training thread + csrda-fragment-worker",
        "one fragment boundary through the async worker",
    ),
    "recv_item": (
        ("arrive", "decoded", "lock_wait", "lock_held", "staged", "applied"),
        "backbone-poll / training thread",
        "one inbound artifact; lock_* carry dur_ns extras",
    ),
    "gov_hold": (
        ("hold",),
        "training thread",
        "one governor hold; extras: dur_ns, fresh_peers, known_slowest",
    ),
    "step_mark": (
        ("begin", "end"),
        "training thread",
        "step boundary anchor for aligning async events to steps",
    ),
}

_lock = threading.Lock()
_state: dict = {"fh": None, "sampled": {}, "counter": {}}

ENABLED = os.environ.get("MESH_PERF_TRACE", "0") == "1"
_SAMPLE_N = max(1, int(os.environ.get("MESH_PERF_TRACE_SAMPLE", "8")))


def _file():
    fh = _state["fh"]
    if fh is None:
        with _lock:
            fh = _state["fh"]
            if fh is None:
                rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
                root = os.environ.get(
                    "MESH_PERF_TRACE_DIR", "/tmp/mesh_perf_trace"
                )
                os.makedirs(root, exist_ok=True)
                fh = open(
                    os.path.join(root, f"trace_rank{rank}.jsonl"),
                    "a",
                    buffering=1 << 16,
                )
                _state["fh"] = fh
    return fh


def sampled(kind: str, event_id: int) -> bool:
    """Decide once per (kind, id) so every phase of a sampled id is kept."""
    if not ENABLED:
        return False
    cache = _state["sampled"]
    key = (kind, event_id)
    hit = cache.get(key)
    if hit is None:
        n = _state["counter"].get(kind, 0) + 1
        _state["counter"][kind] = n
        hit = (n % _SAMPLE_N) == 0
        cache[key] = hit
        if len(cache) > 65536:
            cache.clear()
    return hit


def event(kind: str, event_id: int, phase: str, **extras) -> None:
    """Emit one trace event. Cheap no-op when tracing is off or unsampled."""
    if not ENABLED or not sampled(kind, event_id):
        return
    record = {"t": time.monotonic_ns(), "k": kind, "i": event_id, "p": phase}
    if extras:
        record.update(extras)
    line = json.dumps(record, separators=(",", ":"))
    # _file() takes _lock for first-use init; resolve it BEFORE acquiring the
    # write lock (non-reentrant Lock -> calling it inside deadlocks; Review
    # consolidated finding #1).
    fh = _file()
    with _lock:
        fh.write(line + "\n")


def step_mark(step: int, phase: str) -> None:
    """Anchor event; never sampled out (needed to bracket everything)."""
    if not ENABLED:
        return
    record = {
        "t": time.monotonic_ns(),
        "k": "step_mark",
        "i": int(step),
        "p": phase,
    }
    line = json.dumps(record, separators=(",", ":"))
    fh = _file()  # outside _lock: see event()
    with _lock:
        fh.write(line + "\n")
