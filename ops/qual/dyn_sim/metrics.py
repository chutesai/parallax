"""AT-31 metric math for the Stage 1 simulator.

Pure functions. A missing scrape is None, never a fabricated zero. Committed
control writes are the etcd cluster revision: one committed mutating
transaction advances it once, and a read-only transaction does not. KV Txn
RPC attempts, including reads, are a separate diagnostic and are not compared
to the 100/300 control budget. Proposal rate uses the max across etcd members
(each member applies the same raft log). Lease KeepAlive rate sums members
(each KeepAlive RPC hits one member).
"""
from __future__ import annotations

import re

from ops.qual.dyn_sim.report import percentile

SUSTAINED_TXN_PER_S = 100
BURST_TXN_PER_S = 300
BURST_WINDOW_S = 60
KEEPALIVE_PER_S = 150
# [DECISION] Judged 60s windows split when a sample is missing, or when two
# kept samples are more than 30s apart. The scrape interval is 10s
# (real_sim.SAMPLE_INTERVAL_S). Relay fd scrapes use lsof with an 8s timeout,
# so one slow scrape can land about 18s after the previous stamp; a 15s gap
# would split that healthy sample. 30s still rejects a 70s pair. A discarded
# middle sample is a None and splits on its own; this gap is the backstop for
# a hole whose None was not kept. Compare with ``>`` so a step of exactly 30s
# stays in the window.
MAX_SAMPLE_GAP_S = 30.0

PROPOSAL_METRIC = "etcd_server_proposals_applied_total"
KEEPALIVE_METRIC = "grpc_server_handled_total"
KEEPALIVE_LABELS = {
    "grpc_service": "etcdserverpb.Lease",
    "grpc_method": "LeaseKeepAlive",
}
RENEWED_METRIC = "etcd_debugging_lease_renewed_total"
WATCHER_METRIC = "etcd_debugging_mvcc_watcher_total"
WATCH_STREAM_METRIC = "etcd_debugging_mvcc_watch_stream_total"
TXN_METRIC = "grpc_server_handled_total"
TXN_LABELS = {"grpc_service": "etcdserverpb.KV", "grpc_method": "Txn"}
# Replicated MVCC applies (etcd 3.5). Each voter counts the same committed
# write. This is not the control-transaction counter. Committed control writes
# are the cluster revision, one per mutating txn. KV Txn RPC attempts, reads
# included, are TXN_METRIC / TXN_LABELS and are not a control-budget input.
KV_TXN_METRIC = "etcd_mvcc_txn_total"

_SAMPLE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|NaN|[+-]?Inf)(?:\s+\d+)?$"
)
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def parse_prometheus(text: str) -> list[tuple[str, dict, float]]:
    """Parse a Prometheus text scrape. Comment and blank lines are skipped."""
    samples = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if not match:
            continue
        labels = {}
        if match.group(2):
            for item in _LABEL.finditer(match.group(2)):
                labels[item.group(1)] = item.group(2).replace('\\"', '"').replace("\\\\", "\\")
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        samples.append((match.group(1), labels, value))
    return samples


def _matches(labels: dict, want: dict | None) -> bool:
    if not want:
        return True
    return all(labels.get(key) == value for key, value in want.items())


def metric_sum(text, name: str, labels: dict | None = None):
    """Sum samples of ``name``. None when the series is absent.

    ``text`` may be a scrape string or an already parsed sample list.
    A present series whose samples are all zero sums to 0.
    """
    samples = text if isinstance(text, list) else parse_prometheus(text or "")
    total = None
    for metric, found, value in samples:
        if metric != name or not _matches(found, labels):
            continue
        total = (0.0 if total is None else total) + float(value)
    return total


def _each(texts, name: str, labels: dict | None):
    if not texts:
        return None
    values = []
    for text in texts:
        if text is None:
            return None
        value = metric_sum(text, name, labels)
        if value is None:
            return None
        values.append(value)
    return values


def cluster_sum(texts, name: str, labels: dict | None = None):
    """Sum one series across members. None if any member lacks it."""
    values = _each(texts, name, labels)
    if values is None:
        return None
    return float(sum(values))


def cluster_max(texts, name: str, labels: dict | None = None):
    """Max of one series across members. None if any member lacks it."""
    values = _each(texts, name, labels)
    if values is None:
        return None
    return float(max(values))


def rate(before, after, elapsed):
    """Counter delta over ``elapsed`` seconds.

    None when a sample is missing, ``elapsed`` is not positive, or the
    counter moved backwards. A backwards counter is not a zero rate.
    """
    if before is None or after is None or elapsed is None:
        return None
    try:
        before_f = float(before)
        after_f = float(after)
        elapsed_f = float(elapsed)
    except (TypeError, ValueError):
        return None
    if elapsed_f <= 0 or after_f < before_f:
        return None
    return (after_f - before_f) / elapsed_f


def _gauge_series(series):
    """``(time, value)`` points. A missing or malformed sample is a hole.

    Numeric series are sorted. A series that already contains a hole keeps
    caller order so the hole cannot be sorted away.
    """
    raw = []
    gapped = False
    for item in series or []:
        if item is None:
            gapped = True
            raw.append(None)
            continue
        try:
            if len(item) < 2 or item[1] is None:
                gapped = True
                raw.append(None)
                continue
            raw.append((float(item[0]), float(item[1])))
        except (TypeError, ValueError, IndexError):
            gapped = True
            raw.append(None)
    if not gapped:
        raw.sort()
    return raw


def _contiguous(items, max_gap):
    """Split on holes. ``max_gap`` also splits a step strictly larger than it."""
    segments = []
    current = []
    previous = None
    limit = None if max_gap is None else float(max_gap)
    for item in items:
        if item is None:
            if current:
                segments.append(current)
                current = []
            previous = None
            continue
        stamp = item[0]
        if limit is not None and previous is not None and stamp - previous > limit:
            if current:
                segments.append(current)
            current = []
        current.append(item)
        previous = stamp
    if current:
        segments.append(current)
    return segments


def _max_rate_segment(points, window_f: float):
    if len(points) < 2 or points[-1][0] - points[0][0] < window_f:
        return None
    best = None
    start = 0
    for index in range(len(points)):
        while start + 1 < index and points[index][0] - points[start + 1][0] >= window_f:
            start += 1
        span = points[index][0] - points[start][0]
        if span < window_f:
            continue
        delta = points[index][1] - points[start][1]
        if delta < 0:
            continue
        sample = delta / span
        if best is None or sample > best:
            best = sample
    return best


def sliding_max_rate(series, window: float, max_gap=None):
    """Max counter rate over any continuous span of at least ``window`` seconds.

    ``series`` is ``(time_seconds, cumulative)`` pairs. A None value, or a
    point that is not a number, splits the series. ``max_gap`` (seconds) also
    splits a step strictly larger than that. None when no continuous span
    qualifies, or every such span rewinds. A later complete span can still
    qualify after a hole.
    """
    try:
        window_f = float(window)
    except (TypeError, ValueError):
        return None
    if window_f <= 0:
        return None
    best = None
    for segment in _contiguous(_gauge_series(series), max_gap):
        sample = _max_rate_segment(segment, window_f)
        if sample is not None and (best is None or sample > best):
            best = sample
    return best


def value_stats(lengths) -> dict:
    """Max and p99 of value sizes. An empty successful range is zeros."""
    values = [int(item) for item in lengths]
    if not values:
        return {"max": 0, "p99": 0.0, "count": 0}
    return {
        "max": max(values),
        "p99": float(percentile(values, 99)),
        "count": len(values),
    }


def per_node_mean(pairs):
    """Mean of resource/trainer_count. Skips missing samples and empty workers."""
    samples = []
    for resource, count in pairs or []:
        if resource is None:
            continue
        try:
            trainers = int(count)
            amount = float(resource)
        except (TypeError, ValueError):
            continue
        if trainers <= 0:
            continue
        samples.append(amount / trainers)
    if not samples:
        return None
    return sum(samples) / len(samples)


def population_number(values, how: str = "max"):
    """One number for a complete population. None if any member is missing.

    ``how`` is ``max`` or ``mean``. An empty population is None. This does not
    skip gaps: a sealed gauge must not be computed from the readable subset.
    """
    if not values:
        return None
    if how not in ("max", "mean"):
        raise ValueError(f"unknown population reduction {how}")
    numbers = []
    for value in values:
        if value is None or isinstance(value, bool):
            return None
        try:
            numbers.append(float(value))
        except (TypeError, ValueError):
            return None
    if how == "mean":
        return sum(numbers) / len(numbers)
    return max(numbers)


def byte_rate(total, elapsed):
    """Bytes per second. None when the total is missing or elapsed is not positive."""
    if total is None or elapsed is None:
        return None
    try:
        elapsed_f = float(elapsed)
        total_f = float(total)
    except (TypeError, ValueError):
        return None
    if elapsed_f <= 0:
        return None
    return total_f / elapsed_f


def member_deltas(before_texts, after_texts, name: str, labels: dict | None = None):
    """Per-member counter deltas.

    None when any member lacks the series or any member moved backwards.
    A reset is detected before the deltas are summed or maxed, so one member
    climbing cannot hide another member's rewind.
    """
    before = _each(before_texts, name, labels)
    after = _each(after_texts, name, labels)
    if before is None or after is None or len(before) != len(after):
        return None
    deltas = []
    for left, right in zip(before, after):
        if right < left:
            return None
        deltas.append(right - left)
    return deltas


def _reduced_rate(before_texts, after_texts, name, elapsed, labels, how: str):
    deltas = member_deltas(before_texts, after_texts, name, labels)
    if deltas is None:
        return None
    total = max(deltas) if how == "max" else sum(deltas)
    return rate(0.0, total, elapsed)


def proposal_rate(before_texts, after_texts, elapsed):
    """Raft proposals/s. Max per-member delta, so three voters are not triple-counted.

    None if any member rewinds. This is not the control-transaction rate.
    """
    return _reduced_rate(before_texts, after_texts, PROPOSAL_METRIC, elapsed, None, "max")


def keepalive_rate(before_texts, after_texts, elapsed):
    """LeaseKeepAlive RPCs/s. Per-member deltas summed, every gRPC status code.

    None if any member rewinds. Summing the absolute counters first would hide
    that reset when another member rose by more.
    """
    return _reduced_rate(before_texts, after_texts, KEEPALIVE_METRIC, elapsed, KEEPALIVE_LABELS, "sum")


def renewed_rate(before_texts, after_texts, elapsed):
    """etcd_debugging_lease_renewed_total / s, summed across members."""
    return rate(
        cluster_sum(before_texts, RENEWED_METRIC),
        cluster_sum(after_texts, RENEWED_METRIC),
        elapsed,
    )


def txn_rpc_rate(before_texts, after_texts, elapsed):
    """KV Txn RPC attempts/s, including read-only transactions.

    Diagnostic only. It is not the committed control-write rate and it is not
    compared to the 100/300 control budget. Every gRPC code on
    ``grpc_server_handled_total`` for ``etcdserverpb.KV`` / ``Txn``, per-member
    deltas summed. etcd answers OK when the compare takes the failure branch,
    so a failed compare counts as an attempt. A read-only ``get_many`` is one
    attempt and does not advance the cluster revision. A follower applying the
    raft write does not increment this RPC counter. None if any member lacks
    the series or rewinds. No fallback to ``etcd_mvcc_txn_total`` or to raft
    proposals.
    """
    return _reduced_rate(before_texts, after_texts, TXN_METRIC, elapsed, TXN_LABELS, "sum")


def control_txn_rate(before_texts, after_texts, elapsed):
    """KV Txn attempt diagnostic. Same series as ``txn_rpc_rate``.

    This is not the committed control-write rate. That rate is the cluster
    revision (``control_write_txn_rate``).
    """
    return txn_rpc_rate(before_texts, after_texts, elapsed)


def kv_txn_rate(before_texts, after_texts, elapsed):
    """Replicated MVCC activity/s (``etcd_mvcc_txn_total``). Not the control rate.

    Each member counts transactions it applies locally, so a sum counts one
    committed write once per voter. None if any member lacks the series or
    rewinds. No fallback to the KV Txn RPC counter or to raft proposals.
    """
    return _reduced_rate(before_texts, after_texts, KV_TXN_METRIC, elapsed, None, "sum")


def mvcc_txn_activity_rate(before_texts, after_texts, elapsed):
    """Alias of ``kv_txn_rate``. Reported as ``mvcc_txn_activity_per_s``, not as control txns."""
    return kv_txn_rate(before_texts, after_texts, elapsed)


def aligned_member_series(samples, name: str, labels: dict | None = None):
    """``(time, per-member counters)`` including holes for incomplete scrapes.

    A missing scrape, an empty text list, or a series absent on any member is
    ``(time, None)``. That hole splits a 60s window. None for the whole series
    if a later complete sample rewinds a member or changes the member count,
    compared with the last complete sample rather than with a hole. A stamp
    that is not a number is a hole with no time.
    """
    rows = []
    prev = None
    for item in samples or []:
        try:
            stamp = float(item[0])
        except (TypeError, ValueError, IndexError):
            rows.append(None)
            continue
        texts = item[1] if len(item) > 1 else None
        if not texts or not all(isinstance(text, str) for text in texts):
            rows.append((stamp, None))
            continue
        values = _each(texts, name, labels)
        if values is None:
            rows.append((stamp, None))
            continue
        if prev is not None:
            if len(values) != len(prev):
                return None
            for left, right in zip(prev, values):
                if right < left:
                    return None
        prev = values
        rows.append((stamp, list(values)))
    return rows


def _member_segments(rows, max_gap):
    stamped = []
    for row in rows:
        if row is None or row[1] is None:
            stamped.append(None)
            continue
        stamped.append((float(row[0]), row[1]))
    return _contiguous(stamped, max_gap)


def _member_rate_segment(points, window_f: float, how: str):
    if len(points) < 2 or points[-1][0] - points[0][0] < window_f:
        return None
    best = None
    start = 0
    for index in range(len(points)):
        while start + 1 < index and points[index][0] - points[start + 1][0] >= window_f:
            start += 1
        span = points[index][0] - points[start][0]
        if span < window_f:
            continue
        deltas = [right - left for left, right in zip(points[start][1], points[index][1])]
        if any(delta < 0 for delta in deltas):
            continue
        total = max(deltas) if how == "max" else sum(deltas)
        sample = total / span
        if best is None or sample > best:
            best = sample
    return best


def sliding_member_rate(rows, window: float, how: str = "sum", max_gap=None):
    """Max per-window rate of summed or maxed member deltas.

    ``rows`` is the output of ``aligned_member_series`` (or None). A hole
    splits the series even when ``max_gap`` is None. ``max_gap`` also splits
    a step strictly larger than that. None when the series was rejected or no
    continuous span covers ``window``. A rewind skips that window only.
    """
    if rows is None:
        return None
    try:
        window_f = float(window)
    except (TypeError, ValueError):
        return None
    if window_f <= 0:
        return None
    best = None
    for segment in _member_segments(rows, max_gap):
        sample = _member_rate_segment(segment, window_f, how)
        if sample is not None and (best is None or sample > best):
            best = sample
    return best


def series_rate(rows, how: str = "sum"):
    """Whole-span rate from the first and last complete member samples.

    Holes between those samples stay in the span, so one missing scrape
    understates an unsealed informational rate. None on an empty or rejected
    series, or when a counter moved backwards.
    """
    if not rows:
        return None
    complete = [row for row in rows if row is not None and row[1] is not None]
    if len(complete) < 2:
        return None
    deltas = [right - left for left, right in zip(complete[0][1], complete[-1][1])]
    if any(delta < 0 for delta in deltas):
        return None
    total = max(deltas) if how == "max" else sum(deltas)
    return rate(0.0, total, complete[-1][0] - complete[0][0])


def _peak_segment(points, window_f: float):
    if len(points) < 2 or points[-1][0] - points[0][0] < window_f:
        return None
    best = None
    for index, (start, _value) in enumerate(points):
        for end, _end_value in points[index:]:
            if end - start < window_f:
                continue
            lowest = min(value for stamp, value in points if start <= stamp <= end)
            if best is None or lowest > best:
                best = lowest
    return best


def sustained_peak(series, window: float, max_gap=None):
    """Highest value that held for a continuous ``window`` seconds.

    For every continuous span of at least ``window``, take the minimum sample
    inside it. The result is the maximum of those minima. A brief spike does
    not count. A None sample, a malformed point, or a step strictly larger
    than ``max_gap`` starts a new span. None when no span qualifies. A later
    complete span can still qualify.
    """
    try:
        window_f = float(window)
    except (TypeError, ValueError):
        return None
    if window_f <= 0:
        return None
    best = None
    for segment in _contiguous(_gauge_series(series), max_gap):
        sample = _peak_segment(segment, window_f)
        if sample is not None and (best is None or sample > best):
            best = sample
    return best


def _revision_stamp(item):
    """When this revision was read.

    ``revision_unix`` is the collection time. It is not the Prometheus
    scrape stamp and not the resource-sample stamp. A tuple that does not
    carry it keeps ``item[0]``, which is the only stamp older samples have.
    A present value that is not a number is a hole, not a fallback.
    """
    try:
        extra = item[3] if len(item) > 3 else None
    except (TypeError, IndexError):
        extra = None
    if isinstance(extra, dict) and "revision_unix" in extra:
        try:
            return float(extra["revision_unix"])
        except (TypeError, ValueError):
            return None
    try:
        return float(item[0])
    except (TypeError, ValueError, IndexError):
        return None


def _revision_gauge(samples):
    """``(time, cluster revision)`` points. A missing revision is a hole.

    The revision is one cluster integer. It is not summed across members.
    The time is ``revision_unix`` when the sample recorded one.
    """
    series = []
    for item in samples or []:
        stamp = _revision_stamp(item)
        if stamp is None:
            series.append(None)
            continue
        revision = item[2] if len(item) > 2 else None
        if revision is None or isinstance(revision, bool):
            series.append((stamp, None))
            continue
        try:
            series.append((stamp, float(revision)))
        except (TypeError, ValueError):
            series.append((stamp, None))
    return series


def _observed_revisions(samples):
    """Observed ``(time, revision)`` points. None if any later point is lower.

    A hole is skipped. The comparison is against the previous observed
    revision, so a decrease hidden by a missing sample still rejects the
    series. Both judged fields use this: a dip between the endpoints is not
    a committed rate.
    """
    points = []
    previous = None
    for item in _revision_gauge(samples):
        if item is None or item[1] is None:
            continue
        if previous is not None and item[1] < previous:
            return None
        previous = item[1]
        points.append(item)
    return points


def control_write_txn_rate(samples):
    """Committed control writes/s from the cluster revision.

    Each committed mutating transaction advances the revision once. A
    read-only transaction does not, so a ``get_many`` burst leaves this rate
    at zero. None when fewer than two revisions were observed, the elapsed
    span is not positive, or any observed revision is lower than an earlier
    one. A missing sample stays inside the span between the first and last
    observed revision, and it does not hide a decrease.
    """
    points = _observed_revisions(samples)
    if not points or len(points) < 2:
        return None
    return rate(points[0][1], points[-1][1], points[-1][0] - points[0][0])


def control_measurements(samples) -> dict:
    """Committed write rates plus the KV Txn attempt diagnostic.

    The 100/300 rows read ``control_write_txn_per_s`` and its 60s burst.
    ``kv_txn_attempts_per_s`` counts every KV Txn RPC, reads included, and is
    not a budget input. A failed compare is an attempt and does not advance
    the revision, so it is not a committed write.

    [DECISION] ``etcd_revision_per_s`` is the same sustained series as
    ``control_write_txn_per_s``. It stays on the report as that series. It is
    not a second 100/300 judgment.
    """
    attempt_rows = aligned_member_series(samples, TXN_METRIC, TXN_LABELS)
    attempts = series_rate(attempt_rows, "sum")
    attempts_burst = sliding_member_rate(
        attempt_rows, BURST_WINDOW_S, "sum", max_gap=MAX_SAMPLE_GAP_S,
    )
    points = _observed_revisions(samples)
    if points is None:
        write = None
        write_burst = None
    else:
        write = control_write_txn_rate(samples)
        # Holes stay in the burst series so a missing revision splits the
        # window. ``points`` drops holes and would hide a 20 s gap under the
        # 30 s backstop. The rewind check above already rejected a decrease.
        write_burst = sliding_max_rate(
            _revision_gauge(samples), BURST_WINDOW_S, max_gap=MAX_SAMPLE_GAP_S,
        )
    if write is not None:
        write_source = (
            "etcd cluster revision; each committed mutating txn advances it once; "
            "read-only txns do not"
        )
    else:
        write_source = "unavailable"
    if attempts is not None:
        attempt_source = (
            "grpc_server_handled_total KV Txn summed per member; "
            "diagnostic of RPC attempts including read-only transactions; "
            "not compared to the 100/300 control budget"
        )
    else:
        attempt_source = "unavailable"
    return {
        "control_write_txn_per_s": write,
        "control_write_txn_per_s_burst_60s": write_burst,
        "etcd_revision_per_s": write,
        "kv_txn_attempts_per_s": attempts,
        "kv_txn_attempts_per_s_burst_60s": attempts_burst,
        "control_write_txn_source": write_source,
        "kv_txn_attempts_source": attempt_source,
    }


def at31_reference(metrics: dict) -> dict:
    """Compare committed write rates to the unsealed 100/s and 300 burst references.

    KV Txn attempts are not an input. ``within`` is informational. It does not
    change the simulator exit code. Lease KeepAlive stays on its 150 reference.
    """
    metrics = metrics or {}

    def row(key: str, reference: float) -> dict:
        value = metrics.get(key)
        within = None if value is None else float(value) <= reference
        return {"value": value, "reference": reference, "within": within}

    return {
        "control_write_txn_per_s": row("control_write_txn_per_s", SUSTAINED_TXN_PER_S),
        "control_write_txn_per_s_burst_60s": row("control_write_txn_per_s_burst_60s", BURST_TXN_PER_S),
        "lease_keepalive_per_s": row("lease_keepalive_per_s", KEEPALIVE_PER_S),
    }
