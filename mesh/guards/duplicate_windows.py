"""Layer 4 at the trunk home: contributions that cover the same granted block window.

The data authority hands a sealed fraction of block windows to two learners
(`mesh.data.canon_authority_state._duplicate_offer`); neither is told. Each learner's offer cites
its own grant; the two grants cover the same blocks, so their window digests are equal. Only an
authority-issued duplicate produces two COMPLETED grants of different learners over one window:
a reclaimed window was never completed by its first holder, and a partly reclaimed one covers
other blocks.

This tracker keeps a compact sketch of every accepted contribution, keyed by (window digest,
fragment, class). When a second identity contributes for the same key:

- same base version: the two sketches are compared within the sealed tolerance. Agreement clears
  both. Disagreement puts BOTH into the dispute state and asks the trusted reference learner to
  recompute that window at that base version; whoever does not match the reference was wrong.
- different base versions: the two are not comparable with each other (an update depends on its
  base), so each is sent to the reference at its own base version.

Nobody is struck by a comparison alone. The reference result decides, per identity.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_MAX_INDEX_KEYS = 16_384
_MAX_OPEN_CHECKS = 4_096


def sketches_match(a: np.ndarray, b: np.ndarray, *, min_cosine: float, max_rel_l2: float) -> tuple[bool, float, float]:
    """Whether two contribution sketches agree within the sealed tolerance: (ok, cosine, rel L2)."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    if not (math.isfinite(nx) and math.isfinite(ny)):
        return False, float("nan"), float("inf")
    if nx <= 1e-12 and ny <= 1e-12:
        return True, 1.0, 0.0
    if nx <= 1e-12 or ny <= 1e-12:
        return False, 0.0, 1.0
    cos = float(np.dot(x, y) / (nx * ny))
    rel = float(np.linalg.norm(x - y) / max(nx, ny))
    return (cos >= float(min_cosine) and rel <= float(max_rel_l2)), cos, rel


@dataclass
class _Entry:
    identity: str
    base_version: int
    sketch: np.ndarray
    grant_ids: tuple[str, ...]
    ctx: dict[str, Any]
    round_id: int


@dataclass
class OpenCheck:
    """One (window, fragment, class, base version) waiting for the reference recomputation."""

    check_id: str
    kind: str  # "dispute" (two contributions disagree) | "unpaired" (base versions differ)
    key: tuple[str, int, str]
    base_version: int
    sketches: dict[str, np.ndarray]
    grant_ids: dict[str, tuple[str, ...]]
    ctx: dict[str, Any]
    opened_round: int
    opened_s: float = 0.0


@dataclass
class Resolution:
    check_id: str
    kind: str
    cleared: tuple[str, ...]
    wrong: tuple[str, ...]
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    grant_ids: dict[str, tuple[str, ...]] = field(default_factory=dict)


class DuplicateWindowTracker:
    def __init__(self, *, min_cosine: float, max_rel_l2: float) -> None:
        self.min_cosine = float(min_cosine)
        self.max_rel_l2 = float(max_rel_l2)
        self._lock = threading.Lock()
        self._index: "OrderedDict[tuple[str, int, str], list[_Entry]]" = OrderedDict()
        self._open: "OrderedDict[str, OpenCheck]" = OrderedDict()
        self.counters: dict[str, int] = {
            "contributions_indexed": 0, "duplicated_windows_seen": 0, "pairs_compared": 0, "pairs_agreed": 0,
            "pairs_disputed": 0, "unpaired_sent_to_reference": 0, "reference_requests": 0, "reference_results": 0,
            "identities_cleared_by_reference": 0, "identities_wrong_by_reference": 0, "open_checks_dropped": 0,
        }
        self.confirmed_wrong: dict[str, int] = {}

    def has_partner(self, digest: str, fragment_id: int, cls: str, identity: str) -> bool:
        """Whether another identity already contributed for this window (an authority-issued duplicate)."""
        with self._lock:
            return any(e.identity != str(identity) for e in self._index.get((str(digest), int(fragment_id), str(cls)), ()))

    def observe(
        self,
        *,
        digest: str,
        fragment_id: int,
        cls: str,
        base_version: int,
        identity: str,
        sketch: np.ndarray,
        grant_ids: tuple[str, ...],
        ctx: dict[str, Any],
        round_id: int,
        now_s: float = 0.0,
    ) -> list[OpenCheck]:
        """Index one accepted contribution; returns the reference checks this opens (often none)."""
        key = (str(digest), int(fragment_id), str(cls))
        ident = str(identity)
        new = _Entry(ident, int(base_version), np.asarray(sketch, dtype=np.float32), tuple(grant_ids), dict(ctx), int(round_id))
        opened: list[OpenCheck] = []
        with self._lock:
            entries = self._index.setdefault(key, [])
            self._index.move_to_end(key)
            if any(e.identity == ident for e in entries):
                return []  # one contribution per identity per window
            others = list(entries)
            entries.append(new)
            self.counters["contributions_indexed"] += 1
            while len(self._index) > _MAX_INDEX_KEYS:
                self._index.popitem(last=False)
            if not others:
                return []
            self.counters["duplicated_windows_seen"] += 1
            for o in others[:1]:  # the authority issues a window to two learners, not more
                if o.base_version == new.base_version:
                    ok, _cos, _rel = sketches_match(o.sketch, new.sketch, min_cosine=self.min_cosine, max_rel_l2=self.max_rel_l2)
                    self.counters["pairs_compared"] += 1
                    if ok:
                        self.counters["pairs_agreed"] += 1
                        continue
                    self.counters["pairs_disputed"] += 1
                    opened.append(self._open_check("dispute", key, new.base_version, {o.identity: o, ident: new}, new.ctx, round_id, now_s))
                else:
                    self.counters["unpaired_sent_to_reference"] += 1
                    opened.append(self._open_check("unpaired", key, o.base_version, {o.identity: o}, o.ctx, round_id, now_s))
                    opened.append(self._open_check("unpaired", key, new.base_version, {ident: new}, new.ctx, round_id, now_s))
        return [c for c in opened if c is not None]

    def _open_check(self, kind, key, base_version, parties: dict[str, _Entry], ctx, round_id, now_s) -> OpenCheck | None:
        cid = f"{key[0]}-f{key[1]}-{key[2]}-v{int(base_version)}"
        cur = self._open.get(cid)
        if cur is not None:
            for ident, e in parties.items():
                cur.sketches.setdefault(ident, e.sketch)
                cur.grant_ids.setdefault(ident, e.grant_ids)
            return None
        chk = OpenCheck(
            check_id=cid, kind=kind, key=key, base_version=int(base_version),
            sketches={i: e.sketch for i, e in parties.items()}, grant_ids={i: e.grant_ids for i, e in parties.items()},
            ctx=dict(ctx), opened_round=int(round_id), opened_s=float(now_s),
        )
        self._open[cid] = chk
        self.counters["reference_requests"] += 1
        while len(self._open) > _MAX_OPEN_CHECKS:
            self._open.popitem(last=False)
            self.counters["open_checks_dropped"] += 1
        return chk

    def open_check(self, check_id: str) -> OpenCheck | None:
        with self._lock:
            return self._open.get(str(check_id))

    def open_identities(self) -> set[str]:
        """Identities with a contribution in dispute or awaiting the reference: their escrow stays held."""
        with self._lock:
            return {i for c in self._open.values() for i in c.sketches}

    def open_count(self) -> int:
        with self._lock:
            return len(self._open)

    def resolve(self, check_id: str, ref_sketch: np.ndarray) -> Resolution | None:
        """The trusted reference recomputed this window at this base version: who matches it."""
        with self._lock:
            chk = self._open.pop(str(check_id), None)
            if chk is None:
                return None
            self.counters["reference_results"] += 1
            cleared, wrong, metrics = [], [], {}
            for ident, sk in chk.sketches.items():
                ok, cos, rel = sketches_match(sk, ref_sketch, min_cosine=self.min_cosine, max_rel_l2=self.max_rel_l2)
                metrics[ident] = {"cosine": cos, "rel_l2": rel}
                if ok:
                    cleared.append(ident)
                    self.counters["identities_cleared_by_reference"] += 1
                else:
                    wrong.append(ident)
                    self.counters["identities_wrong_by_reference"] += 1
                    self.confirmed_wrong[ident] = self.confirmed_wrong.get(ident, 0) + 1
            return Resolution(chk.check_id, chk.kind, tuple(cleared), tuple(wrong), metrics, dict(chk.grant_ids))

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"counters": dict(self.counters), "open_checks": len(self._open),
                    "confirmed_wrong": dict(self.confirmed_wrong), "indexed_windows": len(self._index)}
