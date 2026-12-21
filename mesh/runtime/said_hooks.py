"""The counted-and-said hooks of the trusted roles (operations lane).

Each function here is called from ONE line at a place where a trusted role turns a caller away,
drops its item or stalls, and where until now only an in-memory counter (or nothing) recorded it.
The functions only read their arguments, count through :mod:`mesh.runtime.said` and write the
rate-limited ``OPS_SAID`` line to the role's own log; none returns a value a caller uses and none
raises.  The answer the role gives is decided before the hook and is not touched by it.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from mesh.runtime.said import Said

_home_log = logging.getLogger("mesh.runtime.trunk_syncer.syncer")


def _said_of(obj: Any, role: str, emit) -> Said:
    """The Said held by ``obj`` (one per role object, so two homes in one test process do not
    share counters), created on first use."""
    got = obj.__dict__.get("_ops_said")
    if got is None:
        got = obj.__dict__["_ops_said"] = Said(role, emit=emit)
    return got


# ---------------------------------------------------------------------------------- trunk home
def home_offer_refused(syncer: Any, env: Any, reason: Any, *, unauthenticated: bool = False,
                       place: str = "trunk_offer") -> None:
    """A learner's offer this home refuses (``TrunkSyncer._refuse`` and the withheld stale
    payload): the learner and the fragment are named.  A learner refused on every fragment for
    an hour was visible only as ``trunk_refused:<reason>`` numbers on a loopback status page."""
    try:
        said = _said_of(syncer, "home", lambda line: _home_log.warning("%s", line))
        node = int(getattr(env, "node_id", -1))
        claimed = "claimed-" if unauthenticated else ""
        said.say(
            place, reason,
            who=f"{claimed}node{node}.inc{int(getattr(env, 'incarnation', -1))}",
            detail=(f"fragment={int(getattr(env, 'fragment_id', -1))} version={int(getattr(env, 'version', -1))} "
                    f"term={int(getattr(env, 'term', -1))} generation={int(getattr(env, 'fragment_generation', 0))}"),
        )
    except Exception:  # noqa: BLE001 - a line of the log, never a changed answer
        pass


def said_snapshot(obj: Any) -> dict:
    """``{place: {reason: count}}`` of the role object (empty before the first refusal)."""
    try:
        got = obj.__dict__.get("_ops_said")
        return got.snapshot() if got is not None else {}
    except Exception:  # noqa: BLE001
        return {}


# --------------------------------------------------------------------------------------- relay
import threading as _threading

_relay_log = logging.getLogger("mesh.runtime.backbone.server")
_who_local = _threading.local()
_RELAY_SAID_WORDS = ("refused", "rejected", "dropped")


def who(text: Any) -> None:
    """Name the caller of the refusal counted NEXT on this thread (consumed by that count).
    Called on the line before a refusal's counter, never earlier, so a name cannot outlive its
    refusal and be written beside another caller's."""
    try:
        _who_local.text = str(text)
    except Exception:  # noqa: BLE001
        pass


def who_peer(context: Any, what: Any = "") -> None:
    """``who`` from a gRPC context: ``<what>@<peer address>``."""
    try:
        peer = str(context.peer()) if context is not None else "-"
    except Exception:  # noqa: BLE001
        peer = "-"
    who(f"{what}@{peer}" if what != "" else peer)


def who_header(header: Any, context: Any = None) -> None:
    """``who`` from a mailbox header: the composer that says it sends, the destination, the kind."""
    try:
        text = (f"composer{int(header.composer_id)}>dest{int(header.dest_composer)}:{str(header.kind)[:24]}"
                if header is not None else "no-header")
    except Exception:  # noqa: BLE001
        text = "unreadable-header"
    who_peer(context, text)


def relay_counted(servicer: Any, name: str, value: float = 1.0) -> None:
    """A relay counter whose name says refused, rejected or dropped (the one-line hook in
    ``BackboneServicer._record``): the same count, said in the relay's log by its name.  The
    counters themselves were in the health table only, which no file and no log line carried: a
    relay that refused every caller looked like a relay with nothing to do."""
    try:
        text = _who_local.__dict__.pop("text", None)
        said = _said_of(servicer, "relay", lambda line: _relay_log.warning("%s", line))
        said.max_reasons = 512
        said.say("relay", name, who=text, n=max(1, int(value)))
    except Exception:  # noqa: BLE001 - a line of the log, never a changed answer
        pass


# ------------------------------------------------------- admission coordinator and signers (HTTP)
_admission_log = logging.getLogger("mesh.control.validator_admission_service")


def _admission_owner(server: Any):
    """(the object that holds the counters, the role) for an admission HTTP server."""
    coord = getattr(server, "coordinator", None)
    if coord is not None:
        return coord, "admission_coordinator"
    signer = getattr(server, "signer", None)
    if signer is not None:
        return signer, "admission_signer"
    return server, "admission_http"


def http_refused(server: Any, code: Any, obj: Any, who_text: Any) -> None:
    """An HTTP answer of 400 or above from the admission coordinator or a validator's signer
    (the one-line hook in each reply function): counted as ``<code>:<status or first word of the
    error>`` and said with the caller's address.  Answers below 400 are not looked at."""
    try:
        if int(code) < 400:
            return
        owner, role = _admission_owner(server)
        word = ""
        if isinstance(obj, dict):
            word = str(obj.get("status") or "")
            if not word:
                word = str(obj.get("error") or "").split(":", 1)[0].strip().replace(" ", "_")[:40]
        said = _said_of(owner, role, lambda line: _admission_log.warning("%s", line))
        said.say("http", f"{int(code)}:{word or 'error'}", who=who_text)
    except Exception:  # noqa: BLE001 - a line of the log, never a changed answer
        pass


def says_signer_errors(fn):
    """Decorator of the coordinator's call to one signer, ``(url, body, error)``: an error (the
    signer unreachable, timed out, busy, its answer not verifiable, or its refusal) is counted
    by its first word and said with the signer's address.  The tuple is returned untouched."""
    import functools

    @functools.wraps(fn)
    def wrapped(self, url, *args, **kwargs):
        out = fn(self, url, *args, **kwargs)
        try:
            err = out[2]
            if err is not None:
                word = str(err).split(":", 1)[0].strip().replace(" ", "_")[:40]
                said = _said_of(self, "admission_coordinator", lambda line: _admission_log.warning("%s", line))
                said.say("signer_call", word or "error", who=url, kind="degraded" if out[1] is None else "refused")
        except Exception:  # noqa: BLE001
            pass
        return out

    return wrapped


# ------------------------------------------------------------- relay: the trunk home object's intake
_relay_trunk_log = logging.getLogger("mesh.runtime.backbone.trunk_home")


def who_env(e: Any) -> None:
    """``who`` from an offer's envelope as the relay's trunk home holds it (a dict)."""
    try:
        get = e.get if isinstance(e, dict) else (lambda k, d=None: getattr(e, k, d))
        _who_local.text = f"node{int(get('node_id', -1))}.inc{int(get('incarnation', -1))}"
        _who_local.detail = (f"fragment={int(get('fragment_id', -1))} version={int(get('version', -1))} "
                             f"term={int(get('term', -1))}")
    except Exception:  # noqa: BLE001
        pass


def relay_trunk_counted(home: Any, name: str, value: float = 1.0) -> None:
    """A counter of the relay's trunk home whose name says refused, rejected or dropped (the
    one-line hook in ``TrunkHome._record``): said in the relay's log by its name; intake refusals
    carry the learner and the fragment."""
    try:
        text = _who_local.__dict__.pop("text", None)
        detail = _who_local.__dict__.pop("detail", None)
        said = _said_of(home, "relay", lambda line: _relay_trunk_log.warning("%s", line))
        said.max_reasons = 256
        said.say("trunk_intake" if name.startswith("env_") else "trunk_home", name, who=text, detail=detail,
                 n=max(1, int(value)))
    except Exception:  # noqa: BLE001 - a line of the log, never a changed answer
        pass


# ----------------------------------------------------------- relay: classed admission controller
_relay_admission_log = logging.getLogger("mesh.runtime.backbone.admission_control")


def relay_admission_busy(controller: Any, traffic_class: Any, learner_key: Any, service: Any, method: Any,
                         limiter: Any = None) -> None:
    """A call the relay's classed admission controller turns away (no free slot of its class, no
    room or time left in the queue): said with the class, the RPC and the caller's key."""
    try:
        detail = f"rpc={str(service).rsplit('.', 1)[-1]}.{method}"
        try:
            st = limiter.stats() if limiter is not None else {}
            detail += f" in_flight={st.get('in_flight')} slots={st.get('slots')} queued={st.get('queued')}"
        except Exception:  # noqa: BLE001
            pass
        said = _said_of(controller, "relay", lambda line: _relay_admission_log.warning("%s", line))
        said.say("admission_queue", f"busy:{traffic_class}", who=learner_key, detail=detail)
    except Exception:  # noqa: BLE001 - a line of the log, never a changed answer
        pass


# ------------------------------------------------------------------ relay: signed-request dispatcher
_relay_dyn_log = logging.getLogger("mesh.runtime.backbone.dyn_service")


def _dyn_say(dispatcher: Any, args: tuple, word: str, *, kind: str = "refused", detail: Any = None) -> None:
    said = _said_of(dispatcher, "relay", lambda line: _relay_dyn_log.warning("%s", line))
    said.max_reasons = 256
    source = args[4] if len(args) > 4 else None
    said.say("dyn", f"{args[0]}.{args[1]}:{word}", who=source, kind=kind, detail=detail)


def dyn_expired(dispatcher: Any, args: tuple, result: Any) -> None:
    """An answer the dispatcher throws away because its evaluation ended after the caller's
    deadline (the caller is told RETRY_UNAVAILABLE): a stall, said with what the answer was."""
    try:
        from mesh.wire.status import parse_status
        try:
            original = parse_status(result.status).name
        except Exception:  # noqa: BLE001
            original = str(getattr(result, "status", "?"))
        _dyn_say(dispatcher, args, "evaluation_expired", kind="stalled", detail=f"original_status={original}")
    except Exception:  # noqa: BLE001
        pass


def says_dyn_refusals(fn):
    """Decorator of ``DynDispatcher._safe_evaluate``: an answer whose status is not a success is
    counted as ``<service>.<method>:<status>`` and said with the caller's address.  The answer is
    returned untouched."""
    import functools

    @functools.wraps(fn)
    def wrapped(self, *args):
        out = fn(self, *args)
        try:
            from mesh.wire.status import SUCCESS, parse_status
            status = parse_status(out.status)
            if status not in SUCCESS:
                _dyn_say(self, args, status.name)
        except Exception:  # noqa: BLE001
            pass
        return out

    return wrapped


def relay_said_flat(servicer: Any) -> dict:
    """``{"said.<place>.<reason>": count}`` of the relay's signed-request dispatcher and of its
    classed admission controller, for the relay's health table (their refusals are in no other
    counter of that table).  Empty when neither has refused anything; never raises."""
    out: dict = {}
    try:
        dispatcher = getattr(servicer, "dyn_dispatcher", None)
        for obj in (dispatcher, getattr(dispatcher, "_admission", None)):
            got = getattr(obj, "__dict__", {}).get("_ops_said") if obj is not None else None
            if got is not None:
                out.update(got.flat())
    except Exception:  # noqa: BLE001 - Health must always answer
        return {}
    out.update(relay_blob_gauges(servicer))
    return out


# Growth of a relay's blob store above this is said (2 GiB an hour: the hardware run lost 5 to 8).
BLOB_GROWTH_SAID_BYTES_PER_HOUR = 2 << 30
_BLOB_SAMPLE_EVERY_S = 60.0


def _wall() -> float:
    return _time.time()

_BLOB_GROWTH_MIN_SPAN_S = 600.0


def relay_blob_gauges(servicer: Any) -> dict:
    """The size of the relay's blob store (the number the store keeps in memory; no directory is
    walked) and its growth over the last hour, for the health table.  Mirrored version blobs that
    were never released grew a relay's disk by gigabytes an hour with no number anywhere.  Growth
    above ``BLOB_GROWTH_SAID_BYTES_PER_HOUR`` is said (``kind=degraded``).  Samples are taken when
    the health table is read, at most one a minute; growth is 0 until ten minutes are covered."""
    try:
        size = int(servicer.store.blobs.size_bytes())
        now = float(_wall())
        samples = servicer.__dict__.setdefault("_ops_blob_samples", [])
        if not samples or now - samples[-1][0] >= _BLOB_SAMPLE_EVERY_S:
            samples.append((now, size))
        while len(samples) > 1 and now - samples[1][0] >= 3600.0:
            samples.pop(0)
        t0, s0 = samples[0]
        span = now - t0
        growth = (size - s0) * 3600.0 / span if span >= _BLOB_GROWTH_MIN_SPAN_S else 0.0
        if growth > float(BLOB_GROWTH_SAID_BYTES_PER_HOUR):
            said = _said_of(servicer, "relay", lambda line: _relay_log.warning("%s", line))
            said.say("disk", "blob_store_growing", kind="degraded", who=getattr(servicer, "region", None),
                     detail=f"bytes_per_hour={int(growth)} blob_store_bytes={size} over_s={int(span)}")
        return {"blob_store_bytes": float(size), "blob_store_growth_bytes_hour": float(growth)}
    except Exception:  # noqa: BLE001 - Health must always answer
        return {}


# ------------------------------------------------------------------------------- expert owner slot
def owner_row_dropped(worker: Any, reason: str, man: Any, *, detail: str = "") -> None:
    """An evidence row an owner slot drops before the kit sees it, at a place that had no count
    and no line (the expert's window refusing a sender's older row): counted in
    ``rows_dropped_by_reason`` (the table the status file exports) and said in the slot's log."""
    try:
        table = worker.__dict__.setdefault("rows_dropped_by_reason", {})
        table[reason] = int(table.get(reason, 0)) + 1
        try:
            key = str(man.key.wire_key)
        except Exception:  # noqa: BLE001
            key = "?"
        slot = getattr(worker, "slot", "?")
        said = _said_of(worker, "owner_slot", lambda line: print(f"[slot {slot}] {line}", flush=True))
        said.say("evidence_row", reason, who=f"composer{int(getattr(man, 'composer_id', -1))}", kind="dropped",
                 detail=f"slot={slot} expert={key} base_version={int(getattr(man, 'base_version', -1))} {detail}")
    except Exception:  # noqa: BLE001 - a line of the log, never a changed answer
        pass


# ---------------------------------------------------------------------------- corpus (data) server
import json as _json
import time as _time

_canon_log = logging.getLogger("mesh.data.canon_server")


def _peer_of(writer: Any) -> str:
    try:
        peer = writer.get_extra_info("peername")
        return str(peer[0]) if isinstance(peer, (tuple, list)) and peer else str(peer or "-")
    except Exception:  # noqa: BLE001
        return "-"


def canon_answered(server: Any, writer: Any, code: Any, body: Any) -> None:
    """Every answer of the corpus server passes here (the one-line hook in its reply function):
    an answer of 400 or above is counted as ``<code>:<dyn status or first word of the error>``
    and said with the caller's address.  Answers below 400 are not looked at."""
    try:
        if int(code) < 400:
            return
        word = ""
        try:
            doc = _json.loads(bytes(body or b"")[:4096].decode("utf-8", "replace")) if body else {}
            if isinstance(doc, dict):
                word = str(doc.get("dyn_status") or "") or str(doc.get("error") or "").split(":", 1)[0].strip().replace(" ", "_")[:40]
        except Exception:  # noqa: BLE001
            word = ""
        said = _said_of(server, "data_server", lambda line: _canon_log.warning("%s", line))
        said.say("http", f"{int(code)}:{word or 'error'}", who=_peer_of(writer))
    except Exception:  # noqa: BLE001 - a line of the log, never a changed answer
        pass


def canon_dropped(server: Any, writer: Any, reason: str) -> None:
    """A connection the corpus server closes without an answer (its connection cap)."""
    try:
        said = _said_of(server, "data_server", lambda line: _canon_log.warning("%s", line))
        said.say("connection", reason, who=_peer_of(writer), kind="dropped")
    except Exception:  # noqa: BLE001
        pass


def canon_note(obj: Any, what: str, ok: Any, err: Any = None) -> None:
    """Remember when a dependency of the corpus server last answered or failed (``what``:
    ``member_store`` on the server, ``upstream`` on a replica's store).  Read by the deep health."""
    try:
        notes = obj.__dict__.setdefault("_ops_notes", {})
        row = notes.setdefault(what, {"ok_at": None, "err_at": None, "ok": 0, "err": 0, "last_error": ""})
        if ok:
            row["ok_at"] = _time.time(); row["ok"] += 1
        else:
            row["err_at"] = _time.time(); row["err"] += 1
            from mesh.runtime.said import clean_detail
            row["last_error"] = clean_detail(err, 120) if err is not None else ""
    except Exception:  # noqa: BLE001
        pass


def _note_view(row: Any, now: float) -> dict:
    if not row or (row.get("ok_at") is None and row.get("err_at") is None):
        return {"state": "not_seen"}
    ok_at, err_at = row.get("ok_at"), row.get("err_at")
    failing = err_at is not None and (ok_at is None or err_at >= ok_at)
    out = {"state": "failing" if failing else "answering", "ok_total": int(row.get("ok", 0)), "error_total": int(row.get("err", 0))}
    if ok_at is not None:
        out["last_ok_age_s"] = round(now - ok_at, 1)
    if err_at is not None:
        out["last_error_age_s"] = round(now - err_at, 1)
        out["last_error"] = str(row.get("last_error", ""))
    return out


def canon_deep_health(server: Any) -> tuple:
    """``(code, reason, body)`` of the corpus server's ``/healthz/deep``.

    What the server last SAW of its dependencies, from its own requests (no probe is made: the
    page needs no signature, so it must cost nothing and start nothing): the member store it
    authenticates learners against, and for a replica the origin it reads from.  503 when the
    newest observation of either is a failure.  It names no learner, no block and no key: states,
    ages in seconds, totals, and the counts of refused answers by code."""
    try:
        now = _time.time()
        store = getattr(server, "store", None)
        upstream_urls = getattr(store, "upstream_urls", None)
        page = {
            "role": "replica" if upstream_urls else "origin",
            "member_store": _note_view(getattr(server, "__dict__", {}).get("_ops_notes", {}).get("member_store"), now),
            "refused": said_snapshot(server),
            "active_connections": int(getattr(server, "_active_conns", 0) or 0),
            "inflight_requests": int(getattr(server, "_inflight_requests", 0) or 0),
            "backpressure_rejects": int(getattr(server, "backpressure_rejects", 0) or 0),
            "authentication": "on" if getattr(server, "authenticator", None) is not None else "off",
        }
        if upstream_urls:
            page["upstream"] = _note_view(getattr(store, "__dict__", {}).get("_ops_notes", {}).get("upstream"), now)
        failing = [k for k in ("member_store", "upstream") if page.get(k, {}).get("state") == "failing"]
        page["ok"] = not failing
        page["failing"] = failing
        body = _json.dumps(page, sort_keys=True).encode("utf-8")
        return (200, "OK", body) if not failing else (503, "Service Unavailable", body)
    except Exception as exc:  # noqa: BLE001 - a health page always answers
        return 500, "Internal Server Error", _json.dumps({"ok": False, "error": type(exc).__name__}).encode("utf-8")
