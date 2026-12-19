"""Relay outage policy for the backbone client (2026-09-20).

Production evidence (epsilon, 2026-09-20): restarting ONE relay (~2 min
dark) killed every owner homed there. n8 died in ``_evl_publish`` because
five attempts against a refused connection fail in milliseconds each, so
"5 x 120 s" of nominal tolerance collapsed to a few seconds. n5/n7 died on
a NACK the relay only produces while booting
(``evl_append_failed: ExpertVersionLog.append() before start()``), reported
as a terminal refusal. r27 n7 died on DEADLINE_EXCEEDED x5 under overload.

This module is the ONE place that decides
  * which transport failures are an outage (retry with capped exponential
    backoff for a WALL budget, ``MESH_BACKBONE_OUTAGE_BUDGET_S``, default
    600 s) versus a verdict (raise now), and
  * which relay NACK strings are transient (boot / shutdown / overload of
    the relay: retry inside the same budget) versus terminal (the design
    requires the caller to stop: ownership_fenced, term_regression,
    stale_generation, ...).

Everything here is torch-free and grpc-optional so the tables are unit
testable without a relay.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time

try:  # grpc is optional for the tables (tests, tools)
    import grpc
except Exception:  # noqa: BLE001 - grpc absent: name-based matching only
    grpc = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

ENV_BUDGET = "MESH_BACKBONE_OUTAGE_BUDGET_S"
DEFAULT_BUDGET_S = 600.0

# --------------------------------------------------------------- transport --
# gRPC status names that mean "the relay is not answering right now" (down,
# restarting, saturated). Connection refused surfaces as UNAVAILABLE;
# a relay shutting down cancels in-flight streams (CANCELLED); an
# overloaded one misses the per-call deadline (DEADLINE_EXCEEDED). Every
# other status is classified separately below.
TRANSIENT_STATUS_NAMES = ("UNAVAILABLE", "DEADLINE_EXCEEDED", "CANCELLED")
RETRY_LIMITED_STATUS_NAMES = ("UNKNOWN", "INTERNAL", "RESOURCE_EXHAUSTED", "ABORTED")

# UNAVAILABLE details the relay uses for a CONFIGURATION verdict, never an
# outage: waiting cannot heal them (server._require_evl_enabled aborts with
# these while the lane is off or storeless).
NON_OUTAGE_DETAIL_PREFIXES = ("evl_disabled",)

# ------------------------------------------------------------------- nacks --
# ack.error substrings a relay produces ONLY while booting, shutting down,
# or overloaded (mesh/runtime/backbone/server.py, expert_log.py):
#   evl_append_failed: <exc>   PublishState: log.append_many raised
#                              ("ExpertVersionLog.append() before start()"
#                              during boot; "Cannot operate on a closed
#                              database" during shutdown)
#   evl_unavailable            PublishState/SyncExperts: log not open (yet)
#   commit_timeout             expert_log.append: writer slow past
#                              MESH_EVL_APPEND_TIMEOUT_S (row may still land;
#                              the retry dedupes by cid)
#   commit_failed:<exc>        expert_log writer: sqlite error on commit
#   relay failed: <code>       Deliver fan-out: the peer relay leg failed
#   fanout_relay_failed:       Deliver fan-out: peer region relays failed
#   deliver failed after retries   client _deliver exhaustion, re-wrapped
# The relay's own peer-forward path already treats the first group as
# transient (server._evl_forward_one); the client now agrees.
TRANSIENT_NACK_MARKERS = (
    "lane_fence_unavailable",   # relay lane fence under continuous invalidation (fails closed, retry)
    "evl_append_failed",
    "evl_unavailable",
    "commit_timeout",
    "commit_failed",
    "append_timeout",
    "append timeout",
    "log_unavailable",
    "ingest_busy",
    "before start()",
    "closed database",
    "database is locked",
    "relay failed:",
    "fanout_relay_failed",
    "deliver failed after retries",
)

# ack.error substrings that are a VERDICT about the frame or the sender
# from a healthy relay. Retrying can never change them; the caller's
# design decides what to do (drop the frame, fence, exit).
TERMINAL_NACK_MARKERS = (
    "ownership_fenced",
    "evl_fenced",
    "not_key_holder",
    "retired_composer",
    "term_regression",
    "stale_generation",
    "evl_unsupported_kind",
    "evl_disabled",
    "run_mismatch",
    "unparseable",
    "equivocation",
    "state_batch_unpack_failed",
    "truncated item",
    "stream carried",
    "no backbone known for region",
    "refused registration",
)

# ack.error prefixes that mean "this frame has no recipient any more":
# The sender must corroborate this with LOCAL liveness before dropping;
# otherwise a freshly restarted relay can discard a live owner's evidence.
# Relay side (parallel relay task):
# an evidence_batch Deliver to a composer with no liveness for N seconds is
# refused with ``mailbox_retired: composer <id> has no liveness for <n>s``.
DROP_NACK_MARKERS = (
    "mailbox_retired",
)

TRANSIENT = "transient"
TERMINAL = "terminal"
DROP = "drop"


def outage_budget_s(default: float = DEFAULT_BUDGET_S) -> float:
    """``MESH_BACKBONE_OUTAGE_BUDGET_S`` (seconds, >= 0), default 600."""
    raw = os.environ.get(ENV_BUDGET, "")
    if not raw:
        return float(default)
    try:
        return max(0.0, float(raw))
    except ValueError:
        return float(default)


def rpc_status_name(exc: BaseException) -> str:
    """The status NAME of a grpc.RpcError-like exception ('' if unknown).

    Accepts real ``grpc.StatusCode`` members, bare names (test fakes return
    ``"UNAVAILABLE"``) and anything with a ``.name``.
    """
    code = None
    try:
        code = exc.code()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - not an RpcError shape
        return ""
    if code is None:
        return ""
    name = getattr(code, "name", None)
    if isinstance(name, str):
        return name
    return str(code).split(".")[-1].strip("<>() ")


def rpc_details(exc: BaseException) -> str:
    try:
        return str(exc.details() or "")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return ""


def is_transient_rpc_error(exc: BaseException) -> bool:
    """True when ``exc`` is a transport failure worth waiting out.

    A ``grpc.RpcError`` with UNAVAILABLE / DEADLINE_EXCEEDED / CANCELLED
    (unless its details carry a configuration verdict such as
    ``evl_disabled``). A non-RpcError exception is NOT transient: the
    caller decides (register() treats fabric transport errors as such).
    """
    name = rpc_status_name(exc)
    if name not in TRANSIENT_STATUS_NAMES:
        return False
    detail = rpc_details(exc).strip().lower()
    for prefix in NON_OUTAGE_DETAIL_PREFIXES:
        if detail.startswith(prefix):
            return False
    return True


def classify_relay_nack(error: object) -> str:
    """Classify a relay NACK string: ``"drop"``, ``"transient"`` or
    ``"terminal"``.

    ``drop`` (``mailbox_retired:``) is classified first; the caller must
    confirm the owner is dead locally before discarding. Then terminal
    markers win over transient ones (a mixed ``evl_refused:`` reason list
    that names a fence or a term regression is a verdict). An unknown
    NACK is TERMINAL -- exactly the pre-2026-09-20 semantics for every
    NACK -- so a new relay refusal is never silently retried for ten
    minutes.
    """
    text = str(error or "")
    low = text.lower()
    for marker in DROP_NACK_MARKERS:
        if low.startswith(marker) or f" {marker}" in low or f":{marker}" in low:
            return DROP
    for marker in TERMINAL_NACK_MARKERS:
        if marker in low:
            return TERMINAL
    for marker in TRANSIENT_NACK_MARKERS:
        if marker.lower() in low:
            return TRANSIENT
    return TERMINAL


def is_transient_nack(error: object) -> bool:
    return classify_relay_nack(error) == TRANSIENT


def is_drop_nack(error: object) -> bool:
    return classify_relay_nack(error) == DROP


# ------------------------------------------------------------------- clock --
class OutageClock:
    """Process-wide "since when has the relay been failing" clock.

    Every retry site accounts its transient failures here and every
    success clears it. The per-call budget is capped by this clock: a
    call that starts nine minutes into a ten-minute outage gives up at
    the ten-minute mark with everyone else, instead of pinning its worker
    for another ten. Once exhausted, sites fail fast (the pre-fix
    behavior, non-fatal at every non-startup site) until the next success.
    """

    def __init__(self, now=time.monotonic) -> None:
        self._now = now
        self._lock = threading.Lock()
        self._first_failure_at: float | None = None
        self._failures = 0

    def note_failure(self) -> float:
        with self._lock:
            if self._first_failure_at is None:
                self._first_failure_at = self._now()
            self._failures += 1
            return self._first_failure_at

    def note_success(self) -> bool:
        """Clear the window. Returns True when an outage window was open."""
        with self._lock:
            was_open = self._first_failure_at is not None
            self._first_failure_at = None
            self._failures = 0
            return was_open

    def since(self) -> float | None:
        with self._lock:
            return self._first_failure_at

    def elapsed(self) -> float:
        started = self.since()
        return 0.0 if started is None else max(0.0, self._now() - started)

    def exhausted(self, budget_s: float) -> bool:
        started = self.since()
        return started is not None and (self._now() - started) >= float(budget_s)

    @property
    def failures(self) -> int:
        with self._lock:
            return self._failures


OUTAGE_CLOCK = OutageClock()


def reset_outage_clock() -> None:
    OUTAGE_CLOCK.note_success()


# ------------------------------------------------------------------- retry --
_LOG_LOCK = threading.Lock()
_LOG_LAST: dict[str, float] = {}


def _throttled(lane: str, every_s: float = 30.0) -> bool:
    now = time.monotonic()
    with _LOG_LOCK:
        last = _LOG_LAST.get(lane, -1e9)
        if now - last < every_s:
            return False
        _LOG_LAST[lane] = now
        return True


class OutageRetry:
    """Capped exponential backoff bounded by a WALL budget, not a count.

    Usage::

        retry = OutageRetry("evl_publish", record=conn.record)
        while True:
            try:
                ack = stub.Rpc(...)
            except grpc.RpcError as exc:
                if not retry.transient(exc) or not retry.failed(repr(exc)):
                    raise
                retry.wait()
                continue
            retry.succeeded()
            ...

    ``attempts`` is an optional CAP on tries (the restart drain passes 1
    so its poll() replay is the retry); ``budget_s`` defaults to
    ``MESH_BACKBONE_OUTAGE_BUDGET_S``. ``stop`` (a threading.Event) makes
    the sleeps interruptible. ``now``/``sleep``/``clock`` are injectable for
    tests. Per-call timeouts are the caller's; this class never changes them.
    """

    def __init__(
        self,
        lane: str,
        *,
        budget_s: float | None = None,
        attempts: int | None = None,
        base_s: float = 0.5,
        cap_s: float = 8.0,
        stagger_s: float = 0.0,
        record=None,
        stop: threading.Event | None = None,
        now=time.monotonic,
        sleep=time.sleep,
        clock: OutageClock | None = None,
    ) -> None:
        self.lane = str(lane)
        self.budget_s = outage_budget_s() if budget_s is None else max(0.0, float(budget_s))
        self.attempts = None if attempts is None else max(1, int(attempts))
        self.base_s = float(base_s)
        self.cap_s = float(cap_s)
        self.stagger_s = max(0.0, float(stagger_s))
        self._record = record
        self._stop = stop
        self._now = now
        self._sleep = sleep
        self.clock = OUTAGE_CLOCK if clock is None else clock
        self.started = self._now()
        self.failures = 0
        self.last_reason = ""
        self.exhausted_by = ""

    # ---- accounting
    def _rec(self, name: str) -> None:
        if self._record is None:
            return
        try:
            self._record(name)
        except Exception:  # noqa: BLE001 - metrics never break a retry
            pass

    @property
    def elapsed(self) -> float:
        return max(0.0, self._now() - self.started)

    @property
    def remaining(self) -> float:
        return max(0.0, self.budget_s - self.elapsed)

    @staticmethod
    def transient(exc: BaseException) -> bool:
        return is_transient_rpc_error(exc)

    def retryable_rpc(self, exc: BaseException) -> bool:
        """Boot races and overload retain a five-try, 60 s ceiling.

        Once encountered, the tighter bounds cover the rest of this call,
        including mixed statuses; an explicit smaller attempt cap wins.
        """
        if rpc_status_name(exc) in RETRY_LIMITED_STATUS_NAMES:
            self.attempts = min(self.attempts or 5, 5)
            self.budget_s = min(self.budget_s, 60.0)
            return True
        return is_transient_rpc_error(exc)

    def budget_exhausted(self) -> bool:
        """Check before another RPC without counting an unsent attempt."""
        if self.remaining > 0:
            return False
        if not self.exhausted_by:
            self.exhausted_by = "budget"
            self._rec(f"{self.lane}_outage_budget_exhausted")
            self._log(final=True)
        return True

    def failed(self, reason: str = "") -> bool:
        """Account one TRANSIENT failure. True: wait() then retry. False:
        the attempt cap, this call's budget, or the process-wide outage
        window is exhausted -- the caller raises / returns its refusal."""
        if self.exhausted_by:
            # Already gave up: a caller that keeps looping on its own
            # deadline (result fetch) gets the same answer without a
            # second log line or counter bump per iteration.
            return False
        self.failures += 1
        self.last_reason = str(reason)[:200]
        self.clock.note_failure()
        if self._stop is not None and self._stop.is_set():
            self.exhausted_by = "stopped"
            return False
        if self.attempts is not None and self.failures >= self.attempts:
            self.exhausted_by = "attempts"
            return False
        self._rec(f"{self.lane}_retries")
        if self.elapsed >= self.budget_s:
            self.exhausted_by = "budget"
            self._rec(f"{self.lane}_outage_budget_exhausted")
            self._log(final=True)
            return False
        if self.clock.exhausted(self.budget_s):
            self.exhausted_by = "outage_clock"
            self._rec(f"{self.lane}_outage_budget_exhausted")
            self._log(final=True)
            return False
        self._log(final=False)
        return True

    def delay(self) -> float:
        step = self.base_s * (2.0 ** min(30, max(0, self.failures - 1)))
        delay = min(self.cap_s, step) + self.stagger_s
        return max(0.0, min(delay, self.remaining if self.budget_s > 0 else delay))

    def wait(self) -> float:
        delay = self.delay()
        if delay <= 0:
            return 0.0
        if self._stop is not None:
            self._stop.wait(delay)
        else:
            self._sleep(delay)
        return delay

    def succeeded(self) -> None:
        recovered = self.clock.note_success()
        if self.failures and recovered:
            self._rec(f"{self.lane}_outage_recovered")
            print(
                "backbone_outage_recovered="
                + json.dumps(
                    {"lane": self.lane, "failures": self.failures,
                     "elapsed_s": round(self.elapsed, 1)},
                    sort_keys=True,
                ),
                flush=True,
            )

    def _log(self, *, final: bool) -> None:
        if not final and self.failures != 1 and not _throttled(self.lane):
            return
        row = {
            "lane": self.lane,
            "failures": self.failures,
            "elapsed_s": round(self.elapsed, 1),
            "budget_s": round(self.budget_s, 1),
            "outage_s": round(self.clock.elapsed(), 1),
            "reason": self.last_reason[:160],
        }
        if final:
            row["exhausted"] = self.exhausted_by
        print("backbone_outage=" + json.dumps(row, sort_keys=True), flush=True)
        if final:
            logger.warning("backbone outage budget exhausted: %s", row)


def backoff_delay(failures: int, *, base_s: float = 0.5, cap_s: float = 4.0,
                  remaining_s: float | None = None) -> float:
    """Capped exponential delay after ``failures`` consecutive failures
    (1 -> base, 2 -> 2*base, ... capped), never past ``remaining_s``.
    For loops that already own a deadline (fetch_committed, fence,
    publish_round) and only need the cadence, not the budget."""
    delay = min(float(cap_s), float(base_s) * (2.0 ** min(30, max(0, int(failures) - 1))))
    if remaining_s is not None:
        delay = min(delay, max(0.0, float(remaining_s)))
    return max(0.0, delay)


def status_code_of(name: str):
    """grpc.StatusCode member for a NAME (tests / fakes); None without grpc."""
    if grpc is None:
        return None
    return getattr(grpc.StatusCode, name, None)
