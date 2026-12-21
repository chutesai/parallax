"""Learner side of grant-bound weights: which completed grants an offer cites.

A learner trains on corpus blocks handed out by the data authority as grants. When the sealed
`update_guards` block asks for it (`require_grant_ids`), every trunk offer carries, inside the
signed submit preimage, the range ids of the completed grants whose tokens it was trained on. The
trusted home then takes tokens and steps from the data authority's durable completed-grant record,
never from the offer.

This module is the ONE client code path for that: the data client reports each grant that reached
its terminal Complete (`note_completed`), and the offer builder asks which grants to cite
(`cite`) and afterwards reports what happened to the offer (`confirm` / `release`). The real
learner (`TrainerDataClient` and `TrunkLearner`) and the simulator's synthetic learner both use
it; neither has its own copy of the rules.

Rules, all on the learner (an attacker ignores them; the home enforces the same facts from the
authority's records):

- a grant is cited at most once per fragment;
- an offer never claims more tokens or steps than the grants it cites were completed for;
- an offer whose outcome is unknown (transport error after the bytes left) keeps its citations:
  citing them again would be a reuse if the first copy did land;
- an offer the home refused outright gives its citations back.

No torch, no numpy: importable by the schema worker and by the synthetic learner.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

MAX_GRANT_IDS_PER_OFFER = 64  # the wire limit (`Envelope.grant_ids`)
_MAX_TRACKED_GRANTS = 4096


@dataclass(frozen=True)
class Citation:
    """What one offer cites, and the most it may claim."""

    grant_ids: tuple[str, ...] = ()
    tokens: int = 0
    steps: int = 0

    def clamp(self, claimed_tokens: int, claimed_steps: int) -> tuple[int, int]:
        """The offer's `(c_tokens, c_steps)`: the learner's own counters, never above the cited work."""
        if not self.grant_ids:
            return int(claimed_tokens), int(claimed_steps)
        return (
            max(1, min(int(claimed_tokens), int(self.tokens))),
            max(1, min(int(claimed_steps), int(self.steps))),
        )


class GrantCitationLedger:
    """Completed grants of one learner incarnation and which fragment has cited which."""

    def __init__(
        self,
        *,
        tokens_per_step: int = 4096,
        grants_per_offer: int = MAX_GRANT_IDS_PER_OFFER,
        retention_tokens: int = 0,
    ) -> None:
        self.tokens_per_step = max(1, int(tokens_per_step))
        self.grants_per_offer = max(1, min(MAX_GRANT_IDS_PER_OFFER, int(grants_per_offer)))
        self.retention_tokens = max(0, int(retention_tokens))
        self.spot_validation = False          # sealed spot validation (set by `ledger_for`)
        self._lock = threading.Lock()
        # range_id -> {"tokens": int, "interval": Mapping | None, "cum_tokens": int}, in completion order
        self._completed: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        self._cum_tokens: int = 0
        # fragment_id -> range ids already cited there (never cited again on that fragment)
        self._cited: dict[Any, set[str]] = {}
        # offer_id -> (fragment_id, range ids) for offers whose outcome is not known yet
        self._in_flight: "OrderedDict[str, tuple[Any, tuple[str, ...]]]" = OrderedDict()
        self.completed_total = 0
        self.cited_total = 0
        self.released_total = 0

    def note_completed(self, range_id: str, tokens: int, *, interval: Mapping[str, Any] | None = None) -> None:
        """The data authority acknowledged the terminal Complete of this grant."""
        rid = str(range_id)
        tok = int(tokens)
        if not rid or tok <= 0:
            return
        with self._lock:
            if rid in self._completed:
                return
            self._cum_tokens += tok
            self._completed[rid] = {
                "tokens": tok,
                "interval": dict(interval) if isinstance(interval, Mapping) else None,
                "cum_tokens": self._cum_tokens,
            }
            self.completed_total += 1
            while len(self._completed) > _MAX_TRACKED_GRANTS:
                old, _ = self._completed.popitem(last=False)
                for seen in self._cited.values():
                    seen.discard(old)

    def interval_of(self, range_id: str) -> Mapping[str, Any] | None:
        with self._lock:
            rec = self._completed.get(str(range_id))
            return None if rec is None else rec["interval"]

    def cite(self, fragment_id: Any, *, offer_id: str = "") -> Citation:
        """The completed grants this fragment has not cited yet, oldest first, at most `grants_per_offer`.

        ``fragment_id`` is a trunk fragment number, or a string key for expert evidence (one key
        per owner destination or per expert): a grant is cited once per key.
        """
        fid = fragment_id if isinstance(fragment_id, str) else int(fragment_id)
        with self._lock:
            seen = self._cited.setdefault(fid, set())
            picked: list[str] = []
            tokens = 0
            # When grant_record_retention_tokens is sealed (> 0), pick newest uncited grants first
            # and skip grants older than half the retention window behind this learner's completed
            # token cursor so slow fragments never fall behind etcd retention pruning.
            half_ret = self.retention_tokens // 2 if self.retention_tokens > 0 else 0
            items = reversed(self._completed.items()) if self.retention_tokens > 0 else self._completed.items()
            for rid, rec in items:
                if rid in seen:
                    continue
                if half_ret > 0 and (self._cum_tokens - int(rec.get("cum_tokens", self._cum_tokens))) >= half_ret:
                    continue
                picked.append(rid)
                tokens += int(rec["tokens"])
                if len(picked) >= self.grants_per_offer:
                    break
            if not picked:
                return Citation()
            seen.update(picked)
            self.cited_total += len(picked)
            if offer_id:
                self._in_flight[str(offer_id)] = (fid, tuple(picked))
                while len(self._in_flight) > 1024:
                    self._in_flight.popitem(last=False)
            return Citation(grant_ids=tuple(picked), tokens=tokens, steps=max(1, tokens // self.tokens_per_step))

    def confirm(self, offer_id: str) -> None:
        """The home took the offer (or its outcome is unknown): its citations stay spent."""
        with self._lock:
            self._in_flight.pop(str(offer_id), None)

    def release(self, offer_id: str) -> None:
        """The home refused the offer outright: its citations may be used by a later offer."""
        with self._lock:
            ent = self._in_flight.pop(str(offer_id), None)
            if ent is None:
                return
            fid, rids = ent
            seen = self._cited.get(fid)
            if seen is not None:
                for rid in rids:
                    seen.discard(rid)
            self.released_total += len(rids)

    def backlog(self, fragment_id: int) -> int:
        fid = int(fragment_id)
        with self._lock:
            seen = self._cited.get(fid, set())
            return sum(1 for rid in self._completed if rid not in seen)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "completed": int(self.completed_total),
                "cited": int(self.cited_total),
                "released": int(self.released_total),
                "tracked": len(self._completed),
                "in_flight": len(self._in_flight),
            }


def citation_policy(run_object: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The sealed citation parameters, or ``None`` when offers carry no grant ids (the default).

    Selected only by the sealed `update_guards` block: `require_grant_ids` (or `enforce_grant_scope`)
    turns citation on; duplicate assignment (`math_validation_mode` with redundant assignment) makes
    one offer cite exactly one grant, so that two learners given the same block window cite the
    same thing.
    """
    from mesh.control import update_guards as UG

    pol = UG.UpdateGuardsPolicy.from_run_object(run_object) if run_object is not None else None
    if pol is None or not (pol.require_grant_ids or pol.enforce_grant_scope):
        return None
    # sealed spot validation: the unit a trusted machine replays is one offer over one granted window
    one_grant = (pol.math_validation_mode in ("redundant_assignment", "redundant_and_commit")
                 or str(getattr(pol, "spot_validation", "off")) != "off")
    return {
        "tokens_per_step": int(pol.tokens_per_step),
        "grants_per_offer": 1 if one_grant else MAX_GRANT_IDS_PER_OFFER,
        "retention_tokens": int(getattr(pol, "grant_record_retention_tokens", 0) or 0),
        "bind_scalars": bool(pol.require_bound_scalars),
        "spot_validation": str(getattr(pol, "spot_validation", "off")) != "off",
    }


def scalars_bound(run_object: Mapping[str, Any] | None) -> bool:
    """Whether the sealed block puts c_tokens, c_steps, the lane norms and the grant ids inside the
    signed submit preimage (`require_bound_scalars`). Grant ids outside the signature bind nothing."""
    from mesh.control import update_guards as UG

    pol = UG.UpdateGuardsPolicy.from_run_object(run_object) if run_object is not None else None
    return bool(pol is not None and pol.require_bound_scalars)


_REGISTRY_LOCK = threading.Lock()
_REGISTRY: dict[tuple[str, str, int], GrantCitationLedger] = {}


def ledger_for(
    run_object: Mapping[str, Any] | None,
    participant_id: str,
    incarnation: int,
    *,
    create: bool = True,
) -> GrantCitationLedger | None:
    """The ledger shared by the data client and the offer builder of one learner incarnation.

    ``None`` when the sealed block does not ask for citation: callers then do exactly what they did
    before this module existed.
    """
    pol = citation_policy(run_object)
    if pol is None:
        return None
    key = (str((run_object or {}).get("run_id", "")), str(participant_id), int(incarnation))
    with _REGISTRY_LOCK:
        led = _REGISTRY.get(key)
        if led is None and create:
            led = GrantCitationLedger(
                tokens_per_step=pol["tokens_per_step"],
                grants_per_offer=pol["grants_per_offer"],
                retention_tokens=pol.get("retention_tokens", 0),
            )
            led.spot_validation = bool(pol.get("spot_validation"))
            _REGISTRY[key] = led
            # One process hosts a bounded number of incarnations; drop the oldest beyond that.
            while len(_REGISTRY) > 4096:
                _REGISTRY.pop(next(iter(_REGISTRY)))
        return led


def cited_envelope_fields(
    ledger: GrantCitationLedger | None,
    fragment_id: int,
    *,
    offer_id: str,
    claimed_tokens: int,
    claimed_steps: int,
) -> dict[str, Any]:
    """Envelope keyword arguments for one offer: ``{}`` when citation is off or nothing is citable.

    With citation on and at least one completed grant not yet cited on this fragment, returns
    ``grant_ids`` plus ``c_tokens`` and ``c_steps`` clamped to the cited work.
    """
    if ledger is None:
        return {}
    cit = ledger.cite(int(fragment_id), offer_id=str(offer_id))
    if not cit.grant_ids:
        return {}
    c_tokens, c_steps = cit.clamp(int(claimed_tokens), int(claimed_steps))
    return {"grant_ids": cit.grant_ids, "c_tokens": c_tokens, "c_steps": c_steps}


def grant_tokens_of(grant: Mapping[str, Any] | None, parts: Sequence[int] | None = None) -> int:
    """Token count of a grant document as the data authority issued it."""
    if not isinstance(grant, Mapping):
        return int(sum(parts or ()))
    for key in ("token_count", "tokens"):
        if key in grant:
            try:
                return int(grant[key])
            except Exception:
                break
    rng = grant.get("range")
    if isinstance(rng, Mapping):
        return grant_tokens_of(rng, parts)
    vi = grant.get("visit_interval")
    if isinstance(vi, Mapping) and isinstance(vi.get("part_tokens"), (list, tuple)):
        return int(sum(int(x) for x in vi["part_tokens"]))
    return int(sum(parts or ()))


def window_digest(interval: Mapping[str, Any] | None) -> str:
    """Digest of the block window a grant covers (member, epoch, ranks, blocks, tokens): two
    grants issued over the same blocks have the same digest whoever holds them."""
    import hashlib

    from mesh.wire import cbor

    if not isinstance(interval, Mapping):
        return ""
    return hashlib.sha256(cbor.encode([dict(interval)])).hexdigest()[:32]


def offer_content_key(ledger: "GrantCitationLedger | None", grant_ids: Sequence[str], version: int, steps: int) -> str | None:
    """The content key of a SYNTHETIC offer that cites exactly one grant (None otherwise): the one place
    the simulator's learners and owners take it from, so that both are what a trusted replay recomputes."""
    if ledger is None or ledger.grants_per_offer != 1 or len(grant_ids) != 1:
        return None
    return window_content_key(ledger.interval_of(grant_ids[0]), int(version),
                              steps=(int(steps) if getattr(ledger, "spot_validation", False) else None))


def window_content_key(interval: Mapping[str, Any] | None, version: int, *, steps: int | None = None) -> str | None:
    """What a synthetic update is a function of: the granted block window and the base version; with
    sealed spot validation (`steps` given) also the number of inner steps made, as a real update is."""
    dig = window_digest(interval)
    if not dig:
        return None
    return f"{dig}:v{int(version)}" if steps is None else f"{dig}:v{int(version)}:s{int(steps)}"
