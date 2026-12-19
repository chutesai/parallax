"""Trunk seats: the trunk lane names relays by KEY, not by address.

Selected only by the sealed ``legacy_trunk_home.relay_ids`` (absent: nothing here runs and the
trunk lane is addressed by the sealed ``host:port`` strings exactly as before).

Vocabulary
----------
seat
    One entry of the sealed ``legacy_trunk_home.relays`` list. With ``relay_ids`` sealed the
    string is a NAME (the identity every envelope, record, checkpoint and home map digest was
    always bound to); it is no longer dialled.
seat holder
    The relay KEY (hex peer id) that currently serves a seat. At genesis: the sealed
    ``relay_ids[seat]``. Afterwards: the ``seats`` field of the newest validator-quorum-signed
    home map record in the control store (``/<run_id>/trunk/home_map``, epoch strictly
    increasing). So the fragment-to-relay mapping is two signed steps: fragment -> seat (the
    signed home map, as before) and seat -> relay key (the same signed record).
address
    Never sealed and never signed into the seat record. A key's current address comes from the
    relay set: learners take it from the control-signed relay set of the head they verified;
    trusted processes (relays, trunk homes, owner hosts) read the committed relay records of the
    control store, the rows that relay set is signed from.

Lease terms (``claim_terms``): the control store is the term authority. A relay still answers
the lease call, but the term it returns is decided by a compare-and-swap on one row per fragment
in the control store, so a relay with an empty or rolled-back disk cannot hand out a term that
was already used, and a change of (seat holder key, home holder) always gets a strictly higher
term than any term ever granted for that fragment.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from mesh.wire.status import DynError, DynStatus

SEALED_KEY = "relay_ids"
HOME_MAP_KEY = "/{run_id}/trunk/home_map"
TERM_KEY = "/{run_id}/trunk/term/{fragment}"
MAX_SEATS = 256


class SeatUnresolved(RuntimeError):
    """A seat has no holder with a current address (the caller treats the relay as unreachable)."""


def _reject(msg: str) -> DynError:
    return DynError(DynStatus.RECORD_REJECTED, msg)


def _is_relay_id(value: Any) -> bool:
    from mesh.runtime.trunk_home_map import is_relay_id

    return isinstance(value, str) and value == value.strip().lower() and is_relay_id(value)


def validate_sealed(cfg: Mapping[str, Any]) -> None:
    """Shape of the sealed block (called by ``trunk_authority.validate`` when the key is present)."""
    seats = cfg.get(SEALED_KEY)
    relays = cfg.get("relays")
    if type(seats) is not dict or not seats or len(seats) > MAX_SEATS:
        raise _reject("legacy_trunk_home.relay_ids must be a non-empty map of seat name to relay id")
    if type(relays) is not list or set(seats) != {str(r) for r in relays}:
        raise _reject("legacy_trunk_home.relay_ids must name exactly the entries of legacy_trunk_home.relays")
    for name, rid in seats.items():
        if type(name) is not str or not _is_relay_id(rid):
            raise _reject(f"legacy_trunk_home.relay_ids[{name!r}] is not the lower-case hex of a relay peer id")
    if len(set(seats.values())) != len(seats):
        raise _reject("legacy_trunk_home.relay_ids gives one relay id to two seats")
    if cfg.get("dynamic_homes") is not True:
        raise _reject("legacy_trunk_home.relay_ids needs legacy_trunk_home.dynamic_homes (the signed home map carries the seats)")


def sealed_seats(run_object: Mapping[str, Any] | None) -> dict[str, str] | None:
    """Seat name -> genesis relay id, or None when the run does not seal ``relay_ids``."""
    lth = run_object.get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    seats = lth.get(SEALED_KEY) if isinstance(lth, Mapping) else None
    if not isinstance(seats, Mapping) or not seats:
        return None
    return {str(k): str(v) for k, v in seats.items()}


def enabled(run_object: Mapping[str, Any] | None) -> bool:
    return sealed_seats(run_object) is not None


def check_seats(run_object: Mapping[str, Any], seats: Any, *, active_ids: Sequence[str] | None = None) -> dict[str, str]:
    """A ``seats`` field of a home map payload against the sealed seat names.

    Every sealed seat is named exactly once, every holder is a relay id, no relay holds two seats.
    ``active_ids`` (what a validator passes before it signs): every holder must be an ACTIVE relay
    of the committed relay set, so a seat is never signed over to a key the fleet did not admit.
    """
    sealed = sealed_seats(run_object)
    if sealed is None:
        raise DynError(DynStatus.REFUSED_BINDING, "this run does not seal legacy_trunk_home.relay_ids: a home map may not carry seats")
    if not isinstance(seats, Mapping) or set(str(k) for k in seats) != set(sealed):
        raise DynError(DynStatus.REFUSED_BINDING, "home map seats must name exactly the sealed trunk seats")
    out: dict[str, str] = {}
    for name, rid in seats.items():
        if not _is_relay_id(rid):
            raise _reject(f"seat {name!r} holder is not the lower-case hex of a relay peer id")
        out[str(name)] = str(rid)
    if len(set(out.values())) != len(out):
        raise DynError(DynStatus.REFUSED_BINDING, "one relay id holds two trunk seats")
    if active_ids is not None:
        active = {str(a) for a in active_ids}
        for name, rid in out.items():
            if rid not in active:
                raise DynError(DynStatus.NOT_IN_RELAY_SET, f"seat {name!r} holder {rid[:16]} is not an active relay of the committed relay set")
    return out


# ---------------------------------------------------------------------------------------------
# Addresses: from a relay set (learners: the signed one; trusted processes: the committed rows)
# ---------------------------------------------------------------------------------------------

def read_committed_relays(store, run_id: str) -> dict[str, Any]:
    """The ACTIVE relay records of the control store as a relay-set-like mapping.

    The same rows ``mesh.control.relays.build_relay_set`` signs into the head. For trusted
    processes only: a learner never reads the control store.
    """
    from mesh.control import relays as _relays
    from mesh.control import schema as S

    rows, _rev = _relays._rows(store, S.Partition(str(run_id), "relays"))
    return {"entries": [r for r in rows if r.get("status") == "active"]}


def read_verified_relays(store, run_object: Mapping[str, Any], *, record: Callable[[str], None] | None = None) -> dict[str, Any]:
    """The ACTIVE relay records that are PROVEN, as a relay-set-like mapping: what a process routes
    on or a validator signs on.  The rows themselves are any relay's word (every relay holds the
    control store's credentials): a key counts at an address only with the validators' probe
    receipts stored beside its row, or at the address the run seals for it
    (``mesh.control.relay_rows_verified``).  ``read_committed_relays`` is the raw view, for display."""
    from mesh.control import relay_rows_verified as RV

    return RV.read_verified(store, run_object, record=record).as_relay_set()


def endpoints_of(relay_set: Mapping[str, Any] | None) -> dict[str, str]:
    """relay id (hex peer id) -> ``host:port`` of its public bulk endpoint, active entries only.

    An entry whose bulk endpoint is not a plain TCP address is left out (it cannot be dialled),
    never guessed.
    """
    from mesh.participant.rpc import multiaddr_hostport

    out: dict[str, str] = {}
    direct = (relay_set or {}).get("endpoints")
    if isinstance(direct, Mapping):          # already reduced to id -> host:port (bootstrap_relay_set)
        return {str(k): str(v) for k, v in direct.items() if _is_relay_id(str(k)) and str(v).strip()}
    for entry in (relay_set or {}).get("entries", ()) or ():
        if not isinstance(entry, Mapping) or entry.get("status") != "active":
            continue
        peer = entry.get("peer_id")
        rid = bytes(peer).hex() if isinstance(peer, (bytes, bytearray)) else str(entry.get("relay_id", "")).lower()
        if not _is_relay_id(rid):
            continue
        for ep in entry.get("public_endpoints") or ():
            if not isinstance(ep, Mapping) or str(ep.get("service", "")) != "bulk":
                continue
            try:
                out[rid] = multiaddr_hostport(bytes(ep["multiaddr"]))
                break
            except Exception:  # noqa: BLE001 - an undialable hint is not an address
                continue
    return out


def bootstrap_relay_set(run_object: Mapping[str, Any], first_endpoints: Sequence[str], *,
                        fetch: Callable[[str], bytes] | None = None) -> Callable[[], dict[str, Any] | None] | None:
    """A relay set provider for a learner process that holds no head keeper (the native learner's
    training process): the validator-quorum-signed bootstrap record of a run that seals
    ``relay_tier_policy.signed_bootstrap`` (mesh.control.bootstrap_record), fetched from a relay the
    process already knows over a connection it opens, verified against the sealed validator set, never
    older than the one held. None when the run does not seal that record.

    ``first_endpoints``: the addresses the process starts with (the sealed list at genesis). After
    the first record the addresses asked are the record's own, so the process follows the fleet as
    long as it holds one address that still answers.
    """
    try:
        from mesh.control import bootstrap_record as BR
    except ImportError:
        return None
    if not BR.gate(run_object):
        return None
    ask = fetch or BR.fetch_from_relay
    state: dict[str, Any] = {"held": None, "known": [str(e) for e in first_endpoints if str(e).strip()], "turn": 0}

    def provider() -> dict[str, Any] | None:
        known = list(state["known"])
        for i in range(len(known)):
            ep = known[(state["turn"] + i) % len(known)]
            try:
                payload = BR.verify_record(ask(ep), run_object, held=state["held"])
            except Exception:  # noqa: BLE001 - a relay that does not answer, or an answer that does not verify
                continue
            state["turn"] = (state["turn"] + i + 1) % max(1, len(known))
            state["held"] = payload
            eps = {r["peer_id_hex"]: r["bulk"][0] for r in BR.relays_of(payload) if r.get("bulk")}
            if eps:
                state["known"] = sorted(set(eps.values()))
            return {"endpoints": eps}
        return None

    return provider


class SeatDirectory:
    """Seat name -> current holder key -> current address, for one process.

    ``store`` (trusted processes): the control store client; the seats come from the
    quorum-verified home map record and never go back to a lower epoch; the addresses from the
    committed relay records. ``relay_set`` (learners): a callable returning the relay set of the
    signed head the learner verified; a learner holds no seats (it sends an offer to any active
    relay, which forwards it to the fragment's seat) and uses only ``endpoints()``.

    A failed refresh keeps the previous answer; nothing here ever falls back to a sealed address.
    """

    def __init__(self, run_object: Mapping[str, Any], *, store: Any = None,
                 relay_set: Callable[[], Mapping[str, Any] | None] | None = None,
                 poll_s: float = 1.0, clock: Callable[[], float] = time.monotonic) -> None:
        sealed = sealed_seats(run_object)
        if sealed is None:
            raise ValueError("SeatDirectory needs a run that seals legacy_trunk_home.relay_ids")
        if (store is None) == (relay_set is None):
            raise ValueError("SeatDirectory takes exactly one of store= (trusted process) and relay_set= (learner)")
        self.run_object = dict(run_object)
        self.run_id = str(run_object["run_id"])
        self._store = store
        self._relay_set = relay_set
        self._poll_s = float(poll_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._seats: dict[str, str] = dict(sealed)
        self._epoch = 0
        self._endpoints: dict[str, str] = {}
        self._last = float("-inf")
        self.refresh_errors = 0
        self.last_error = ""

    # -- state ---------------------------------------------------------------------------------
    def refresh(self, *, force: bool = False) -> None:
        now = self._clock()
        with self._lock:
            if not force and now - self._last < self._poll_s:
                return
            self._last = now
        try:
            if self._store is not None:
                self._refresh_seats()
                # key -> address only from PROVEN rows (S8: an unsigned row moved a seat's address)
                eps = endpoints_of(read_verified_relays(self._store, self.run_object))
            else:
                eps = endpoints_of(self._relay_set())
            if eps:
                with self._lock:
                    self._endpoints = eps
        except Exception as exc:  # noqa: BLE001 - keep the previous answer
            self.refresh_errors += 1
            self.last_error = f"{type(exc).__name__}: {str(exc)[:200]}"

    def _refresh_seats(self) -> None:
        from mesh.runtime.trunk_home_map import verify_signed_home_map

        row, _ = self._store.get(HOME_MAP_KEY.format(run_id=self.run_id))
        if row is None:
            return
        try:
            verified = verify_signed_home_map(bytes(row.value), run_object=self.run_object, min_epoch=self._epoch + 1)
        except DynError as exc:
            if "min_epoch" in str(exc):
                return          # the record we already hold
            raise
        self.adopt(verified)

    def adopt(self, verified: Mapping[str, Any]) -> bool:
        """Take the seats of an already quorum-verified home map; a lower or equal epoch is ignored."""
        seats = verified.get("seats")
        epoch = int(verified.get("epoch", 0))
        if not isinstance(seats, Mapping):
            return False
        with self._lock:
            if epoch <= self._epoch:
                return False
            self._seats = {str(k): str(v) for k, v in seats.items()}
            self._epoch = epoch
        return True

    @property
    def epoch(self) -> int:
        return self._epoch

    def seats(self) -> dict[str, str]:
        self.refresh()
        with self._lock:
            return dict(self._seats)

    def holder(self, seat: str) -> str | None:
        return self.seats().get(str(seat))

    def is_seat(self, name: str) -> bool:
        with self._lock:
            return str(name) in self._seats

    # -- answers -------------------------------------------------------------------------------
    def resolve(self, seat: str) -> str:
        """Current ``host:port`` of the relay that holds ``seat``."""
        self.refresh()
        with self._lock:
            rid = self._seats.get(str(seat))
            ep = self._endpoints.get(rid or "")
        if ep is None:
            self.refresh(force=True)
            with self._lock:
                rid = self._seats.get(str(seat))
                ep = self._endpoints.get(rid or "")
        if rid is None:
            raise SeatUnresolved(f"{seat!r} is not a trunk seat of this run")
        if ep is None:
            raise SeatUnresolved(f"trunk seat {seat!r} is held by relay {rid[:16]}, which has no active record with a bulk address")
        return ep

    def endpoints(self) -> list[str]:
        """Every active relay's bulk address, ordered by relay id (what a learner may send to)."""
        self.refresh()
        with self._lock:
            return [self._endpoints[k] for k in sorted(self._endpoints)]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"epoch": self._epoch, "seats": dict(self._seats), "endpoints": dict(self._endpoints),
                    "refresh_errors": self.refresh_errors, "last_error": self.last_error}


def directory_from_env(run_object: Mapping[str, Any], env: Mapping[str, str]) -> SeatDirectory | None:
    """The seat directory of a trusted process, from the control store endpoints it was started with.

    None when the run does not seal ``relay_ids`` or the process has no control store endpoints.
    """
    if not enabled(run_object):
        return None
    raw = str(env.get("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", "") or env.get("MESH_DYN_ETCD_ENDPOINTS", "") or "").strip()
    if not raw:
        return None
    from mesh.control.client import EtcdControlStore, follow_members_if_sealed

    eps = [(e if "://" in e else f"http://{e}") for e in (x.strip() for x in raw.split(",")) if e]
    store = EtcdControlStore(eps, timeout=3.0)
    try:
        follow_members_if_sealed(store, run_object)
    except Exception:  # noqa: BLE001 - following the member list is an extra, never a start condition
        pass
    return SeatDirectory(run_object, store=store)


def current_record(store, run_object: Mapping[str, Any]) -> dict[str, Any]:
    """The newest quorum-verified home map record (epoch 0 and the sealed seats when none was published)."""
    from mesh.runtime.trunk_home_map import resolve_home_map, verify_signed_home_map

    row, _ = store.get(HOME_MAP_KEY.format(run_id=str(run_object["run_id"])))
    if row is not None:
        return verify_signed_home_map(bytes(row.value), run_object=run_object, min_epoch=1)
    lth = run_object["legacy_trunk_home"]
    names = [str(r) for r in lth["relays"]]
    n_fragments = int(lth.get("n_fragments", 24))
    env = {"MESH_TRUNK_RELAYS": ",".join(names), "MESH_TRUNK_HOME_MAP": str(lth.get("home_map") or ""),
           "MESH_TRUNK_FRAGMENTS": str(n_fragments)}
    return {"epoch": 0, "home_map": resolve_home_map(names, env=env, n_fragments=n_fragments),
            "seats": dict(sealed_seats(run_object) or {}), "signers": ()}


def publish_seats(store, run_object: Mapping[str, Any], *, assign: Mapping[str, str], validator_urls: Sequence[str],
                  caller_seed: bytes | None = None, home_map: Mapping[int, str] | None = None,
                  dry_run: bool = False, timeout_s: float = 5.0) -> dict[str, Any]:
    """The operator's step: give trunk seats to other relay keys (``assign``: seat name -> relay id).

    Reads the newest signed record, changes only the named seats, asks the validators (each signs
    with its own key in its own process, after checking the new holder is an ACTIVE relay of the
    committed relay set) and writes the quorum-signed record at epoch + 1 with a compare-and-swap,
    so two operators cannot both publish the same epoch. The fragment-to-seat map is unchanged
    unless ``home_map`` is given. Refuses a holder that is not active or that already holds a seat.
    """
    from mesh.control.client import Cmp, Put
    from mesh.runtime.trunk_home_map import collect_quorum_signed_home_map

    if not enabled(run_object):
        raise DynError(DynStatus.REFUSED_BINDING, "this run does not seal legacy_trunk_home.relay_ids")
    key = HOME_MAP_KEY.format(run_id=str(run_object["run_id"]))
    row, _ = store.get(key)
    cur = current_record(store, run_object)
    seats = dict(cur["seats"])
    for name, rid in assign.items():
        if str(name) not in seats:
            raise DynError(DynStatus.REFUSED_BINDING, f"{name!r} is not a trunk seat of this run")
        seats[str(name)] = str(rid).lower()
    active = endpoints_of(read_committed_relays(store, str(run_object["run_id"])))
    seats = check_seats(run_object, seats, active_ids=sorted(active))
    new_map = {int(k): str(v) for k, v in (home_map if home_map is not None else cur["home_map"]).items()}
    plan = {"epoch": int(cur["epoch"]) + 1, "seats": seats, "changed": {k: v for k, v in seats.items() if cur["seats"].get(k) != v},
            "addresses": {k: active.get(v) for k, v in seats.items()}, "home_map_changed": new_map != dict(cur["home_map"])}
    if dry_run:
        return {"dry_run": True, **plan}
    raw, verified = collect_quorum_signed_home_map(
        run_object=run_object, epoch=plan["epoch"], home_map=new_map, validator_urls=list(validator_urls),
        caller_seed=caller_seed, seats=seats, timeout_s=float(timeout_s))
    cmp = Cmp(key, "MOD", "EQUAL", int(row.mod_revision)) if row is not None else Cmp(key, "VERSION", "EQUAL", 0)
    res = store.txn([cmp], [Put(key, raw)])
    if not getattr(res, "succeeded", False):
        raise DynError(DynStatus.UNKNOWN_COMMIT, "another home map record was published first; read it and try again")
    return {"dry_run": False, **plan, "signers": list(verified.get("signers") or ())}


# ---------------------------------------------------------------------------------------------
# Lease terms: the control store decides
# ---------------------------------------------------------------------------------------------

MAX_TERM = (1 << 53) - 1          # the same bound the term authority and every reader of a term use


def _term_row(value: bytes) -> dict[str, Any]:
    from mesh.wire import cbor

    doc = cbor.decode(bytes(value), max_size=4096)
    if (not isinstance(doc, dict) or doc.get("v") != 1 or type(doc.get("term")) is not int
            or not 1 <= doc["term"] <= MAX_TERM
            or type(doc.get("holder_id")) is not int or not isinstance(doc.get("relay_id"), str)
            or len(doc["relay_id"]) > 256):
        raise _reject("malformed trunk term row")
    return doc


def _term_row_or_none(value: bytes) -> dict[str, Any] | None:
    """A term row as a WRITER of the rows reads it: a row that does not parse, or names a term outside
    the range, is a row nobody honest wrote (every relay holds the store credentials). It is not a
    reason to refuse every lease of the fragment for ever: it counts as no row and is replaced, by
    compare-and-swap on its revision, with the next lease."""
    try:
        return _term_row(value)
    except Exception:  # noqa: BLE001 - not CBOR, wrong shape, term out of range
        return None


def read_terms(store, run_id: str, fragments: Sequence[int]) -> dict[int, dict[str, Any] | None]:
    out: dict[int, dict[str, Any] | None] = {}
    for f in sorted({int(x) for x in fragments}):
        row, _ = store.get(TERM_KEY.format(run_id=run_id, fragment=f))
        out[f] = None if row is None else _term_row_or_none(row.value)
    return out


def granted_through(store, run_id: str, fragments: Sequence[int]) -> set[str]:
    """The relay keys through which the last lease of each of ``fragments`` was granted (term rows).

    A home's mailbox cursor is a sequence number of ONE relay's store. When the rows name a relay
    other than the seat's current holder, the cursor a home resumed with belongs to the lost
    relay's store and the home starts the new relay's mailbox from the beginning (envelopes for
    versions already committed are refused by version, so a replay cannot be merged twice).
    """
    return {str(d["relay_id"]) for d in read_terms(store, run_id, fragments).values() if d is not None}


def claim_terms(store, run_id: str, fragments: Sequence[int], *, holder_id: int, relay_id: str,
                local_term: int = 0, now_ms: int | None = None, attempts: int = 6,
                authoritative_term: int = 0) -> int:
    """The lease term for ``fragments`` held by home ``holder_id`` through relay key ``relay_id``.

    One row per fragment in the control store, changed only by compare-and-swap on its revision:
    - every row already names (holder, relay key): the term is the highest of those rows and of
      ``local_term`` (a renewal or a restart of the same pair keeps its term);
    - any row names another pair: the term is strictly above every term in every row;
    - no row yet: ``max(1, local_term)``.
    All rows are then written at that term in one transaction. Raises ``DynError(UNKNOWN_COMMIT)``
    when the transaction keeps losing to concurrent writers (the caller refuses the lease).

    The rows are not signed: every relay can write them. A row that does not parse or is out of
    range counts as no row and is replaced. A term above ``MAX_TERM`` is never written or returned
    (``DynError``: the rows are used up, which only somebody with store credentials can bring
    about; under ``legacy_trunk_home.signed_terms`` the term does not come from these rows at all).

    ``authoritative_term`` (signed terms: the validators' grant the caller verified): the rows are
    written at exactly that term whatever they held, and it is returned. They then only record
    which relay key the lease went through.
    """
    from mesh.control.client import Cmp, Put
    from mesh.wire import cbor

    frags = sorted({int(f) for f in fragments})
    if not frags:
        raise _reject("claim_terms needs fragments")
    if not _is_relay_id(relay_id):
        raise _reject("claim_terms needs the relay's key id")
    holder = int(holder_id)
    for _ in range(max(1, int(attempts))):
        rows: dict[int, tuple[dict[str, Any] | None, int]] = {}
        for f in frags:
            row, _rev = store.get(TERM_KEY.format(run_id=run_id, fragment=f))
            rows[f] = (None, 0) if row is None else (_term_row_or_none(row.value), int(row.mod_revision))
        present = [doc for doc, _m in rows.values() if doc is not None]
        floor = max((int(d["term"]) for d in present), default=0)
        other = any(int(d["holder_id"]) != holder or str(d["relay_id"]) != relay_id for d in present)
        if int(authoritative_term):
            term = int(authoritative_term)
        elif other:
            term = max(floor + 1, int(local_term))
        else:
            term = max(floor, int(local_term), 1)
        if not 1 <= term <= MAX_TERM:
            raise DynError(DynStatus.REFUSED_STATE, f"trunk term {term} is outside the range 1..{MAX_TERM}")
        ts = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
        body = cbor.encode({"v": 1, "term": int(term), "holder_id": holder, "relay_id": str(relay_id), "granted_at_ms": ts})
        cmps, puts = [], []
        for f in frags:
            doc, mod = rows[f]
            if doc is not None and int(doc["term"]) == term and int(doc["holder_id"]) == holder and str(doc["relay_id"]) == relay_id:
                cmps.append(Cmp(TERM_KEY.format(run_id=run_id, fragment=f), "MOD", "EQUAL", mod))
                continue
            key = TERM_KEY.format(run_id=run_id, fragment=f)
            # (a row that exists but does not parse has a revision too: it is replaced, not created)
            cmps.append(Cmp(key, "MOD", "EQUAL", mod) if mod else Cmp(key, "VERSION", "EQUAL", 0))
            puts.append(Put(key, body))
        if not puts:
            return term
        res = store.txn(cmps, puts)
        if getattr(res, "succeeded", False):
            return term
    raise DynError(DynStatus.UNKNOWN_COMMIT, "trunk term claim lost every compare-and-swap; the lease is refused")
