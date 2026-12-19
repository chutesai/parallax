"""The directory of admitted members of the existing tier: who holds a composer id.

ONE function answers "which key holds composer id N" for every process that
checks a member's signature on a mailbox call (a relay on Deliver, Poll and
Register; an expert owner and a trusted owner host on evidence).  A member is
in the directory only while ALL of these hold in the control store:

* its ``part/<pid>`` row says ``live`` and carries a 32 byte key;
* no ``fence/<pid>/<incarnation>`` row exists for the incarnation of that row;
* where open admission is sealed, the validator-signed admission log and the
  ``revoke/<pid>`` rows do not revoke that incarnation.

Anything that cannot be read or verified fails closed: the lookup answers
None (nobody holds the id) until a later read succeeds.

Freshness: a table is never served more than ``ttl_s`` (2 s by default) after
the moment its rebuild STARTED reading the control store, so a revocation or a
fence takes effect on every lookup at most ``ttl_s`` after it is committed.
A failed rebuild is not retried for ``RETRY_S`` (0.5 s), which bounds the
store reads an attacker can cause by sending statements while the store is
unreachable.  Memory: one row per live member, at most ``MAX_MEMBERS``; a
store holding more refuses all.

Cost (measured, an unpublished measurement): a rebuild is three
prefix reads (part/, fence/, revoke/) and the admission log head.  Each
revocation row's validator signatures are checked ONCE and remembered by the
row's modification revision.  Callers do not queue behind a rebuild: once the
table is older than half its bound the next caller rebuilds it (one at a time)
while every other caller is still answered from the table in hand; callers
wait only when the table is past its bound, and then for one rebuild.
"""
from __future__ import annotations

import threading
import time
from typing import Any

__all__ = ["MemberDirectory", "directory_for"]


class MemberDirectory:
    TTL_S = 2.0
    RETRY_S = 0.5
    MAX_MEMBERS = 65_536

    def __init__(self, store: Any, run_object: Any, *, partition: Any = None, ttl_s: float | None = None,
                 hwm_path: Any = None, head_log_head_provider: Any = None) -> None:
        self.store = store
        self.run_object = run_object
        self.partition = partition
        self.ttl_s = float(self.TTL_S if ttl_s is None else ttl_s)
        self._hwm_path = hwm_path
        self._head_provider = head_log_head_provider if callable(head_log_head_provider) else None
        self._lock = threading.Lock()
        self._rebuild_lock = threading.Lock()
        self._revocation_cache: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        self.revocation_rows_verified = 0
        self._built_at = float("-inf")
        self._table: list[tuple[int, int, bytes]] | None = None
        self._reader = None
        self.rebuilds = 0
        self.failed_rebuilds = 0

    # -- reading ---------------------------------------------------------
    def _build(self) -> list[tuple[int, int, bytes]]:
        from mesh.control import members as M, open_admission as OA, schema as S

        ro = self.run_object
        if self.store is None or not isinstance(ro, dict) or not ro.get("run_id"):
            raise RuntimeError("no control store or run object")
        part = self.partition if self.partition is not None else S.Partition(str(ro["run_id"]), "members")
        rows, rev = OA.store_prefix(self.store, part.key("part/"))
        live: list[tuple[str, int, int, int, bytes]] = []
        for row in rows:
            try:
                pdoc = M.PARTICIPANT_RECORD.decode(row.value)
            except Exception:  # noqa: BLE001 - an undecodable row names no member
                continue
            pub = pdoc.get("node_pubkey")
            if pdoc.get("status") != "live" or not isinstance(pub, (bytes, bytearray)) or len(pub) != 32:
                continue
            inc = int(pdoc.get("incarnation", 0) or 0)
            if inc < 1:
                continue
            base = int(pdoc.get("composer_base", 0))
            live.append((str(pdoc.get("participant_id") or ""), inc, base,
                         base + max(1, int(pdoc.get("composer_count", 1))), bytes(pub)))
            if len(live) > self.MAX_MEMBERS:
                raise RuntimeError("member directory over its bound")
        if not live:
            return []
        # Fences: one prefix read at the revision of the member rows.
        fence_prefix = part.key("fence/")
        fenced: set[tuple[str, int]] = set()
        frows, _ = OA.store_prefix(self.store, fence_prefix, revision=rev)
        for row in frows:
            tail = str(row.key)[len(fence_prefix):].split("/")
            if len(tail) >= 2:
                try:
                    fenced.add((tail[0], int(tail[1])))
                except ValueError:
                    fenced.add((tail[0], -1))
        fenced_any = {pid for pid, inc in fenced if inc == -1}
        revoked: dict[str, dict[str, Any]] = {}
        if OA.is_enabled(ro):
            if self._reader is None:
                self._reader = OA.OpenAdmissionStoreReader(
                    self.store, ro, partition=part, hwm_path=self._hwm_path,
                    head_log_head_provider=self._head_provider,
                )
            # Raises when the log cannot be verified: the caller then refuses everybody.
            revoked = self._revoked(part)
        table: list[tuple[int, int, bytes]] = []
        for pid, inc, lo, hi, pub in live:
            if (pid, inc) in fenced or pid in fenced_any:
                continue
            rv = revoked.get(pid)
            if rv is not None and inc >= int(rv.get("min_incarnation", 1) or 1):
                continue
            table.append((lo, hi, pub))
        return table

    def _revoked(self, part: Any) -> dict[str, dict[str, Any]]:
        """Every revoked participant, as ``OpenAdmissionStoreReader.list_revoked_participants``
        gives it (the signed log is verified, a corrupt row or a row missing from under a
        logged revocation counts as revoked), with each row's signatures checked once per
        modification revision of the row."""
        from mesh.control import open_admission as OA
        from mesh.wire import ids
        from mesh.wire.status import DynError

        _head_doc, log_state = self._reader.verify_log_integrity()
        prefix = part.key(OA.PREFIX_REVOKE + "/")
        rows, _ = OA.store_prefix(self.store, prefix)
        out: dict[str, dict[str, Any]] = {}
        cache: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        for row in rows:
            pid = str(row.key)[len(prefix):]
            if not ids.is_hex64(pid):
                continue
            stamp = (int(getattr(row, "mod_revision", 0) or 0), len(row.value))
            hit = self._revocation_cache.get(pid)
            if hit is not None and stamp[0] > 0 and hit[0] == stamp:
                rec = hit[1]
            else:
                try:
                    rec = OA.verify_revocation_record(row.value, run_object=self.run_object, participant_id=pid)
                except DynError:
                    rec = {"participant_id": pid, "min_incarnation": 1, "reason": "corrupt-revocation-fail-closed"}
                self.revocation_rows_verified += 1
            cache[pid] = (stamp, rec)
            out[pid] = rec
        self._revocation_cache = cache          # only rows that exist now are remembered
        if log_state is not None:
            for pid, st in log_state.items():
                if bytes(st.get("revoke_digest") or OA.ZERO_DIGEST) != OA.ZERO_DIGEST and pid not in out:
                    out[pid] = {"participant_id": pid, "min_incarnation": int(st.get("revoke_min_incarnation", 1)),
                                "reason": "revocation-row-deleted-tamper-detected"}
        return out

    def _rebuild(self) -> list[tuple[int, int, bytes]] | None:
        """One rebuild (the caller holds ``_rebuild_lock``).  The table is stamped with the
        time the rebuild started: nothing read later can be older than that."""
        started = time.monotonic()
        try:
            table = self._build()
            ok = True
        except Exception:  # noqa: BLE001 - unreadable or unverifiable: nobody holds anything
            table = None
            ok = False
        with self._lock:
            self._table = table
            self._built_at = started
            if ok:
                self.rebuilds += 1
            else:
                self.failed_rebuilds += 1
        return table

    def _current(self) -> list[tuple[int, int, bytes]] | None:
        with self._lock:
            age = time.monotonic() - self._built_at
            table = self._table
        if table is not None and age <= self.ttl_s:
            if age < self.ttl_s / 2.0 or not self._rebuild_lock.acquire(blocking=False):
                return table            # fresh; or somebody is rebuilding and this table is within its bound
            try:
                return self._rebuild()  # refreshed early by this caller; the others are not held up
            finally:
                self._rebuild_lock.release()
        if table is None and age <= self.RETRY_S:
            return None
        # Past its bound (or never built): nobody is answered from it.  One caller rebuilds,
        # the others wait for that rebuild and use its result.
        with self._rebuild_lock:
            with self._lock:
                age = time.monotonic() - self._built_at
                table = self._table
            if (table is not None and age <= self.ttl_s) or (table is None and age <= self.RETRY_S):
                return table
            return self._rebuild()

    def lookup(self, composer_id: int) -> bytes | None:
        """Key of the live, unfenced, unrevoked member whose composer range holds
        ``composer_id``; None when there is none or the directory cannot be read."""
        table = self._current()
        if not table:
            return None
        cid = int(composer_id)
        found = None
        for lo, hi, pub in table:
            if lo <= cid < hi:
                if found is not None and found != pub:
                    return None  # two live members claim the id: believe neither
                found = pub
        return found


def directory_for(holder: Any, attr: str, store: Any, run_object: Any, **kw: Any) -> MemberDirectory | None:
    """The directory cached on ``holder`` under ``attr`` for exactly this store and
    run object (a new one when either changed); None when there is no store."""
    if store is None or not isinstance(run_object, dict):
        return None
    cur = getattr(holder, attr, None)
    if isinstance(cur, MemberDirectory) and cur.store is store and cur.run_object is run_object:
        return cur
    cur = MemberDirectory(store, run_object, **kw)
    try:
        setattr(holder, attr, cur)
    except Exception:  # noqa: BLE001 - a holder that cannot keep it gets an uncached directory
        pass
    return cur
