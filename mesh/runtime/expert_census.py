"""The live learner census, and the evidence cohort drawn from it.

Why this exists.  Which learners send evidence for a version of an expert is decided by a
sampling rule that needs a fleet size.  A sealed fleet size cannot be right for a run that
starts with a handful of learners and grows to a thousand: too small and every learner
sends for every expert (the owner slot keeps 32 of a thousand rows), too large and a
version whose sampled cohort holds no live learner is never folded, so the version never
advances and the cohort never changes.  With ``MESH_EVL_CENSUS`` sealed the fleet size is
a number the trusted side states and signs while the run is going.

The census.  One record in the control store, ``owner-hosts/census`` in the run's
``ownership`` partition, beside the owner host map and made the same way: validators
agree on the next record without any one of them holding more than its own key (one
proposes, each signs a proposal it finds justified from its OWN count, anyone assembles
the envelope at the sealed threshold).  The record is ``{v, run_id, epoch, learners,
prev_learners, issued_at_ms}`` inside a validator quorum envelope.  No new trust root: the
signers are the run's sealed validator quorum, under a domain of its own.  ``epoch``
rises by one every ``MESH_EVL_CENSUS_EPOCH_S`` seconds whether or not the count changed:
the epoch is the clock of the cohort rule, the same number for every party, and nobody's
wall clock enters a cohort.  ``learners`` is the sum of the session counts in the vouches
the relays committed under their control-store leases (``learner_tier.build_relay_vouch``:
relay-signed, constant size, gone when the relay's lease ends), as each validator reads
them; the count moves only when it left a band of one eighth around the last census.

Who reads it.  An owner slot and a relay read the control store.  A learner is given the
record's stored bytes by its relay in the stream that already carries the owner host map
(``SyncExperts``), and verifies the quorum with its own run object.

The cohort.  For expert ``e``, version ``v`` and a learner ``c``::

    rank(e, v, c) * 1000 * learners  <  2**64 * sample_k * oversample_milli * 2**widen

``rank`` is the 64-bit hash the sampling has always used.  The expected cohort is
``sample_k * oversample`` learners at any fleet size; with ``learners`` at or below that
everybody is in.  ``widen`` is the number of re-draws the version has had: it starts at 0
and rises by one every ``MESH_EVL_CENSUS_REDRAW_EPOCHS`` census epochs for as long as the
version stands, so the cohort of a version that nobody folded doubles until it holds every
learner.  Cohorts are nested: a re-draw adds members and removes none, and a change of the
census moves only the members at the margin.  A version is never reshuffled.

No starvation.  ``epochs_until_everyone`` is the bound: a version that stood for that
many census epochs has every learner in its cohort, whatever the census says.  With a
census of 1,000, 16 a version, a factor of 2 and re-draws every 2 epochs it is 10 epochs.

Who computes what.  The slot counts a version's epochs from the census epoch it held when
it made the version (journalled with the fold); the fold check recomputes each row's
membership from that and from the signed census record the journal keeps for the row.  A
learner does not know when its slot made a version: it counts from the first census epoch
at which it considered the version, and one epoch later than that, so that what a learner
sends its slot admits.

Nothing here runs unless the sealed expert profile carries ``MESH_EVL_CENSUS``.
"""
from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from mesh.wire import cbor

DOMAIN_CENSUS = b"mesh/expert/learner-census/v1\x00"
KEY_CENSUS = "owner-hosts/census"
PREFIX_CENSUS_PROPOSAL = "owner-hosts/census-proposal/"
PREFIX_CENSUS_SIG = "owner-hosts/census-sig/"

SEALED_CENSUS = "MESH_EVL_CENSUS"
SEALED_EPOCH_S = "MESH_EVL_CENSUS_EPOCH_S"
SEALED_OVERSAMPLE = "MESH_EVL_CENSUS_OVERSAMPLE"
SEALED_REDRAW_EPOCHS = "MESH_EVL_CENSUS_REDRAW_EPOCHS"
SEALED_KEYS = (SEALED_CENSUS, SEALED_EPOCH_S, SEALED_OVERSAMPLE, SEALED_REDRAW_EPOCHS)

DEFAULT_EPOCH_S = 30
DEFAULT_OVERSAMPLE_MILLI = 2000
DEFAULT_REDRAW_EPOCHS = 2
MIN_EPOCH_S, MAX_EPOCH_S = 2, 3600
MIN_OVERSAMPLE_MILLI, MAX_OVERSAMPLE_MILLI = 1000, 16000
MIN_REDRAW_EPOCHS, MAX_REDRAW_EPOCHS = 1, 64
MAX_LEARNERS = 1 << 24
MAX_WIDEN = 40
MAX_CENSUS_BYTES = 8192

REQUEST_METADATA_KEY = "x-mesh-evl-census-known"
ONLY_METADATA_KEY = "x-mesh-evl-census-only"
KIND_CENSUS = "expert_census"


class CensusError(Exception):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = str(reason)


# --------------------------------------------------------------------- policy

@dataclass(frozen=True)
class CensusPolicy:
    sample_k: int
    oversample_milli: int = DEFAULT_OVERSAMPLE_MILLI
    redraw_epochs: int = DEFAULT_REDRAW_EPOCHS
    epoch_s: int = DEFAULT_EPOCH_S


def parse_oversample_milli(raw: Any) -> int:
    """The sealed factor as thousandths (``"2"`` and ``"2.0"`` are 2000, ``"1.5"`` is 1500).
    At most three decimals, so that no party rounds a float."""
    s = str(raw).strip()
    whole, _, frac = s.partition(".")
    if not whole.isdigit() or (frac and not frac.isdigit()) or len(frac) > 3:
        raise ValueError(f"{SEALED_OVERSAMPLE} must be a decimal with at most three places, got {raw!r}")
    return int(whole) * 1000 + int((frac + "000")[:3])


def validate_sealed_env(env: Mapping[str, Any]) -> str:
    """'' when the census keys of a sealed expert profile's map are well formed, else why not."""
    present = [k for k in SEALED_KEYS if k in env]
    if not present:
        return ""
    if str(env.get(SEALED_CENSUS, "")) != "1":
        return f"{present[0]} needs {SEALED_CENSUS} \"1\" (and {SEALED_CENSUS} is \"1\" or absent)"
    if str(env.get("MESH_EVL_OWNER_HOSTING", "") or "").strip().lower() != "trusted_hosts":
        return f"{SEALED_CENSUS} needs trusted owner hosts (MESH_EVL_OWNER_HOSTING trusted_hosts)"
    try:
        if int(str(env.get("MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE", "0")).strip() or "0") <= 0:
            raise ValueError
    except ValueError:
        return f"{SEALED_CENSUS} needs a cohort size (MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE above 0)"
    if str(env.get("MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE_FLEET_SIZE", "") or "").strip() not in ("", "0"):
        return f"{SEALED_CENSUS} and a sealed fleet size (MESH_FEDERATED_RELORA_EVIDENCE_SAMPLE_FLEET_SIZE) exclude each other"
    for key, lo, hi in ((SEALED_EPOCH_S, MIN_EPOCH_S, MAX_EPOCH_S), (SEALED_REDRAW_EPOCHS, MIN_REDRAW_EPOCHS, MAX_REDRAW_EPOCHS)):
        if key in env:
            s = str(env[key]).strip()
            if not s.isdigit() or not lo <= int(s) <= hi:
                return f"{key} must be a whole number in {lo}..{hi}"
    if SEALED_OVERSAMPLE in env:
        try:
            milli = parse_oversample_milli(env[SEALED_OVERSAMPLE])
        except ValueError as exc:
            return str(exc)
        if not MIN_OVERSAMPLE_MILLI <= milli <= MAX_OVERSAMPLE_MILLI:
            return f"{SEALED_OVERSAMPLE} must be in 1..16"
    return ""


def census_policy(policy_or_run_object: Any) -> CensusPolicy | None:
    """The sealed census rule, or None when the sealed expert profile does not select it."""
    from mesh.runtime.legacy_expert_profile import SealedExpertLanePolicy, extract_expert_lane_policy

    try:
        pol = (policy_or_run_object if isinstance(policy_or_run_object, SealedExpertLanePolicy)
               else extract_expert_lane_policy(policy_or_run_object))
    except Exception:  # noqa: BLE001
        return None
    if not bool(getattr(pol, "census", False)) or int(pol.sample_k) <= 0:
        return None
    if str(getattr(pol, "owner_hosting", "") or "") != "trusted_hosts":
        return None
    return CensusPolicy(
        sample_k=int(pol.sample_k),
        oversample_milli=int(getattr(pol, "census_oversample_milli", DEFAULT_OVERSAMPLE_MILLI)),
        redraw_epochs=int(getattr(pol, "census_redraw_epochs", DEFAULT_REDRAW_EPOCHS)),
        epoch_s=int(getattr(pol, "census_epoch_s", DEFAULT_EPOCH_S)),
    )


# --------------------------------------------------------------------- cohort

def contributor_rank(layer_ordinal: int, expert_id: int, base_version: int, composer_id: int) -> int:
    seed = f"{int(layer_ordinal)}:{int(expert_id)}:{int(base_version)}:{int(composer_id)}".encode()
    return int.from_bytes(hashlib.blake2b(seed, digest_size=8).digest(), "big")


def widen_steps(census_epoch: int, start_epoch: int, redraw_epochs: int) -> int:
    """Re-draws a version has had at ``census_epoch`` when it has stood since ``start_epoch``."""
    return max(0, min(MAX_WIDEN, (int(census_epoch) - int(start_epoch)) // max(1, int(redraw_epochs))))


def cohort_is_everyone(rule: CensusPolicy, learners: int, widen: int) -> bool:
    n = int(learners)
    if n <= 0:
        return True
    return (int(rule.sample_k) * int(rule.oversample_milli)) << max(0, min(MAX_WIDEN, int(widen))) >= 1000 * n


def cohort_member(rule: CensusPolicy, *, layer_ordinal: int, expert_id: int, base_version: int,
                  composer_id: int, learners: int, widen: int) -> bool:
    """THE membership rule (whole numbers only: every party gets the same answer)."""
    if cohort_is_everyone(rule, learners, widen):
        return True
    rank = contributor_rank(layer_ordinal, expert_id, base_version, composer_id)
    return rank * 1000 * int(learners) < ((int(rule.sample_k) * int(rule.oversample_milli)) << int(widen)) << 64


def widen_until_everyone(rule: CensusPolicy, learners: int) -> int:
    """The smallest number of re-draws after which the cohort holds every learner."""
    j = 0
    while not cohort_is_everyone(rule, learners, j):
        j += 1
    return j


def epochs_until_everyone(rule: CensusPolicy, learners: int, *, learner_side: bool = False) -> int:
    """Census epochs a version must stand before every learner is in its cohort: at the slot,
    or (``learner_side``) by a learner's own, one epoch later, count."""
    return int(rule.redraw_epochs) * widen_until_everyone(rule, learners) + (1 if learner_side else 0)


def staleness_bound_s(policy_or_run_object: Any, eff_max_staleness_s: float) -> float:
    """The longest a relay may hold a standing version back from a reader under a sealed census:
    one sealed wait (``redraw_epochs`` census epochs).  After it the version's cohort is re-drawn,
    and a learner newly in the cohort must hold the version to send for it; a relay that kept
    deferring it (the sealed staleness bound is 30 minutes) would turn the re-draw into nothing.
    Without the census: ``eff_max_staleness_s`` unchanged."""
    rule = census_policy(policy_or_run_object)
    if rule is None:
        return float(eff_max_staleness_s)
    wait = float(rule.redraw_epochs * rule.epoch_s)
    return wait if float(eff_max_staleness_s) <= 0.0 else min(float(eff_max_staleness_s), wait)


# --------------------------------------------------------------------- record

@dataclass(frozen=True)
class Census:
    run_id: str
    epoch: int = 0
    learners: int = 0
    prev_learners: int = 0
    issued_at_ms: int = 0
    mod_revision: int = 0

    def payload(self) -> dict[str, Any]:
        return {"v": 1, "run_id": self.run_id, "epoch": int(self.epoch), "learners": int(self.learners),
                "prev_learners": int(self.prev_learners), "issued_at_ms": int(self.issued_at_ms)}

    def counts(self) -> tuple[int, ...]:
        """The learner counts a row may be admitted under at this epoch: this census's and the
        one before it (a learner may hold the previous record for a moment)."""
        if self.epoch <= 0:
            return (0,)
        return (int(self.learners),) if self.epoch == 1 else (int(self.learners), int(self.prev_learners))


def empty_census(run_id: str) -> Census:
    return Census(str(run_id))


def census_from_payload(payload: Any, *, run_id: str, mod_revision: int = 0) -> Census:
    if type(payload) is not dict or set(payload) != {"v", "run_id", "epoch", "learners", "prev_learners", "issued_at_ms"}:
        raise CensusError("malformed_census", "fields")
    if payload["v"] != 1 or payload["run_id"] != str(run_id):
        raise CensusError("malformed_census", "version or run")
    for name, lo, hi in (("epoch", 1, 1 << 40), ("learners", 0, MAX_LEARNERS), ("prev_learners", 0, MAX_LEARNERS),
                         ("issued_at_ms", 1, 1 << 62)):
        if type(payload[name]) is not int or not lo <= payload[name] <= hi:
            raise CensusError("malformed_census", name)
    return Census(str(run_id), int(payload["epoch"]), int(payload["learners"]), int(payload["prev_learners"]),
                  int(payload["issued_at_ms"]), int(mod_revision))


def verify_census_bytes(raw: bytes, *, run_object: Mapping[str, Any], mod_revision: int = 0) -> Census:
    """Verify the sealed validator quorum on a census record and decode it."""
    from mesh.control import open_admission as _OA

    if not isinstance(raw, (bytes, bytearray)) or not 0 < len(raw) <= MAX_CENSUS_BYTES:
        raise CensusError("malformed_census", "size")
    try:
        obj = cbor.decode(bytes(raw))
    except Exception as exc:  # noqa: BLE001
        raise CensusError("malformed_census", repr(exc)[:120]) from None
    try:
        payload, _signers = _OA.verify_validator_quorum(dict(run_object), DOMAIN_CENSUS, obj)
    except Exception as exc:  # noqa: BLE001
        raise CensusError("census_quorum_refused", str(exc)[:200]) from None
    return census_from_payload(payload, run_id=str(run_object["run_id"]), mod_revision=mod_revision)


def _partition(run_id: str):
    from mesh.control import schema as _S

    return _S.Partition(str(run_id), "ownership")


def read_census(store: Any, run_object: Mapping[str, Any]) -> Census:
    row, _rev = store.get(_partition(str(run_object["run_id"])).key(KEY_CENSUS))
    if row is None:
        return empty_census(str(run_object["run_id"]))
    return verify_census_bytes(row.value, run_object=run_object, mod_revision=int(row.mod_revision))


class CensusView:
    """A cached, verified view of the census that never goes back to an older epoch.

    With a control store (an owner slot, a relay) ``current`` reads it at most every
    ``max_age_s``.  Without one (a learner) the view holds what ``take`` was shown."""

    RAW_KEPT = 64

    def __init__(self, store: Any, run_object: Mapping[str, Any], *, max_age_s: float = 1.0) -> None:
        self._store = store
        self._ro = dict(run_object)
        self._max_age = float(max_age_s)
        self._lock = threading.Lock()
        self._census = empty_census(str(run_object["run_id"]))
        self._raw = b""
        self._raw_by_epoch: dict[int, bytes] = {}
        self._read_at = 0.0
        self.refused = 0
        self.taken = 0

    def _keep(self, census: Census, raw: bytes) -> None:
        self._census, self._raw = census, bytes(raw)
        self._raw_by_epoch[int(census.epoch)] = bytes(raw)
        while len(self._raw_by_epoch) > self.RAW_KEPT:
            self._raw_by_epoch.pop(min(self._raw_by_epoch))
        self.taken += 1

    def raw(self) -> bytes:
        with self._lock:
            return self._raw

    def raw_of(self, epoch: int) -> bytes:
        """The signed record of one of the last epochs this view held (``b""`` when not kept)."""
        with self._lock:
            return self._raw_by_epoch.get(int(epoch), b"")

    def take(self, raw: bytes) -> Census | None:
        """A record somebody showed: kept when its quorum verifies and it is not older."""
        try:
            got = verify_census_bytes(bytes(raw), run_object=self._ro)
        except CensusError:
            with self._lock:
                self.refused += 1
            return None
        with self._lock:
            if got.epoch > self._census.epoch:
                self._keep(got, bytes(raw))
            return self._census

    def current(self, *, force: bool = False) -> Census:
        now = time.monotonic()
        with self._lock:
            if self._store is None or (not force and now - self._read_at < self._max_age):
                return self._census
            try:
                row, _rev = self._store.get(_partition(str(self._ro["run_id"])).key(KEY_CENSUS))
                if row is not None and int(row.mod_revision) != int(self._census.mod_revision):
                    got = verify_census_bytes(row.value, run_object=self._ro, mod_revision=int(row.mod_revision))
                    if got.epoch >= self._census.epoch:
                        self._keep(got, bytes(row.value))
                    else:
                        self.refused += 1
            except CensusError:
                self.refused += 1
            except Exception:  # noqa: BLE001 - keep the last verified census
                pass
            self._read_at = now
            return self._census


# ---------------------------------------------------------- the slot's book

class SlotCohortBook:
    """An owner slot's side of the rule: the census epoch each version of its experts began at.

    A version made by a fold (or a version step without one) began at the census epoch the
    slot held when it made it, which the journal keeps.  The first version of an expert
    began at epoch 1.  A version this holder cannot place (it should not happen: the
    checkpoint keeps the number) counts as begun at epoch 1, which admits more, never less."""

    VERSIONS_KEPT = 8

    def __init__(self, rule: CensusPolicy) -> None:
        self.rule = rule
        self._starts: dict[str, dict[int, int]] = {}
        self.unplaced_versions = 0

    def note_version(self, wire_key: str, version: int, start_epoch: int) -> None:
        book = self._starts.setdefault(str(wire_key), {})
        book[int(version)] = max(1, int(start_epoch))
        for v in sorted(book)[:-self.VERSIONS_KEPT]:
            book.pop(v, None)

    def start_epoch(self, wire_key: str, version: int) -> int:
        if int(version) <= 0:
            return 1
        got = self._starts.get(str(wire_key), {}).get(int(version))
        if got is None:
            self.unplaced_versions += 1
            return 1
        return got

    def starts_of(self, wire_key: str) -> dict[int, int]:
        return dict(self._starts.get(str(wire_key), {}))

    def admits(self, census: Census, *, wire_key: str, layer_ordinal: int, expert_id: int, base_version: int,
               composer_id: int) -> tuple[bool, int]:
        """(whether a row is in its version's cohort at ``census``, the re-draws counted)."""
        widen = widen_steps(census.epoch, self.start_epoch(wire_key, base_version), self.rule.redraw_epochs)
        for learners in census.counts():
            if cohort_member(self.rule, layer_ordinal=layer_ordinal, expert_id=expert_id, base_version=base_version,
                             composer_id=composer_id, learners=learners, widen=widen):
                return True, widen
        return False, widen


# -------------------------------------------------------- the learner's book

class LearnerCohortBook:
    """A learner's side: the first census epoch at which it considered each version, and its
    own, one epoch later, count of re-draws from there (see the module's last paragraph)."""

    VERSIONS_KEPT = 4

    def __init__(self, rule: CensusPolicy) -> None:
        self.rule = rule
        self._first: dict[tuple[int, int], dict[int, int]] = {}      # (layer, expert) -> version -> first epoch
        self.asked = 0
        self.without_a_census = 0

    def member(self, census: Census | None, *, layer_ordinal: int, expert_id: int, base_version: int,
               composer_id: int) -> bool:
        self.asked += 1
        if census is None or census.epoch <= 0:
            # No census was ever issued or shown: everybody, as without the key.
            self.without_a_census += 1
            return True
        book = self._first.setdefault((int(layer_ordinal), int(expert_id)), {})
        first = book.get(int(base_version))
        if first is None:
            first = book[int(base_version)] = int(census.epoch)
            for v in sorted(book)[:-self.VERSIONS_KEPT]:      # only the newest versions of an expert are kept
                book.pop(v, None)
        widen = widen_steps(census.epoch - 1, first, self.rule.redraw_epochs)
        return cohort_member(self.rule, layer_ordinal=layer_ordinal, expert_id=expert_id, base_version=base_version,
                             composer_id=composer_id, learners=census.learners, widen=widen)


# ------------------------------------------------------------ the validators

def count_live_learners(store: Any, run_object: Mapping[str, Any], *, now_ms: int | None = None) -> tuple[int, int]:
    """(live learner sessions, relays counted), from the vouches the relays committed.

    A vouch counts when it is attached to a live control-store lease, is signed by a relay the
    relay records name as active, is under its own key, and has not expired."""
    from mesh.control import learner_tier as LT
    from mesh.control import schema as S
    from mesh.wire import ids

    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    active: dict[bytes, bytes] = {}
    rows, _ = store.range_prefix(S.Partition(str(run_object["run_id"]), "relays").key("relay/"), page=256)
    for row in rows:
        try:
            rec = S.RELAY_RECORD.decode(row.value)
            if rec.get("status") == "active":
                peer = bytes(rec["peer_id"])
                active[peer] = ids.pubkey_from_peer_id(peer)
        except Exception:  # noqa: BLE001
            continue
    admission = LT.LearnerAdmissionStore(store, run_object)
    prefix = admission.vouch_prefix()
    total = relays = 0
    rows, _ = store.range_prefix(prefix, page=256)
    for row in rows:
        if int(getattr(row, "lease", 0) or 0) <= 0:
            continue
        try:
            body = LT.verify_relay_vouch(row.value, run_object=run_object, active_relays=active, now_ms=now, check_expiry=True)
            if bytes(body["relay_peer_id"]).hex() != str(row.key)[len(prefix):]:
                continue
        except Exception:  # noqa: BLE001
            continue
        total += int(body["session_count"])
        relays += 1
    return total, relays


def next_learners(prev: int, counted: int) -> int:
    """The count the next census states: the last one while the count stays within an eighth of it."""
    prev, counted = int(prev), max(0, int(counted))
    return prev if abs(counted - prev) <= prev // 8 else counted


def _count_tolerance(a: int, b: int) -> int:
    return max(2, max(int(a), int(b)) // 4)


def census_is_justified(cur: Census, nxt: Census, *, counted: int, now_ms: int, epoch_s: int, max_skew_ms: int = 5000) -> str:
    """'' when a validator may sign ``nxt`` after ``cur`` given its own count and clock."""
    if nxt.run_id != cur.run_id or nxt.epoch != cur.epoch + 1:
        return "not_the_next_census"
    if nxt.prev_learners != cur.learners:
        return "previous count misstated"
    if cur.epoch > 0 and nxt.issued_at_ms < cur.issued_at_ms + int(epoch_s) * 1000:
        return "too early"
    if nxt.issued_at_ms > int(now_ms) + int(max_skew_ms):
        return "issued in the future"
    if nxt.issued_at_ms < int(now_ms) - int(epoch_s) * 1000 - int(max_skew_ms):
        return "stale proposal"
    if abs(int(nxt.learners) - int(counted)) > _count_tolerance(nxt.learners, counted):
        return "count differs from mine"
    return ""


class CensusAssigner:
    """One validator's part in issuing the census.  Holds ONE validator key."""

    def __init__(self, store: Any, run_object: Mapping[str, Any], *, validator_id: str, validator_seed: bytes,
                 proposal_timeout_s: float = 6.0, clock_ms: Callable[[], int] | None = None,
                 counter: Callable[[], tuple[int, int]] | None = None) -> None:
        from nacl.signing import SigningKey

        from mesh.control import learner_tier as LT
        from mesh.control import open_admission as _OA

        rule = census_policy(run_object)
        if rule is None:
            raise CensusError("not_selected", "the sealed expert profile does not select the census")
        if not LT.is_enabled(run_object):
            raise CensusError("no_learner_tier", "the census counts the learner tier's sessions; the run seals no learner tier")
        vmap, threshold, _policy = _OA.validator_map(dict(run_object))
        if validator_id not in vmap or bytes(SigningKey(bytes(validator_seed)).verify_key) != vmap[validator_id]:
            raise CensusError("not_a_sealed_validator", validator_id)
        self._store = store
        self._ro = dict(run_object)
        self.run_id = str(run_object["run_id"])
        self.rule = rule
        self.validator_id = str(validator_id)
        self._seed = bytes(validator_seed)
        self._threshold = int(threshold)
        self._proposal_timeout_s = float(proposal_timeout_s)
        self._proposal_seen: dict[int, float] = {}
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._counter = counter or (lambda: count_live_learners(self._store, self._ro, now_ms=self._clock_ms()))
        self._max_skew_ms = max(5000, int((self._ro.get("timing") or {}).get("max_skew", 5000) or 5000))
        self.published = 0
        self.proposed = 0
        self.signed = 0
        self.refused: dict[str, int] = {}
        self.last_refusal = ""
        self.last_count = (0, 0)
        self.last_census = empty_census(self.run_id)

    def status(self) -> dict[str, Any]:
        c = self.last_census
        return {"census_epoch": c.epoch, "census_learners": c.learners, "census_issued_at_ms": c.issued_at_ms,
                "census_published": self.published, "census_proposed": self.proposed, "census_signed": self.signed,
                "census_refused": dict(self.refused), "census_counted": list(self.last_count)}

    def tick(self) -> str:
        """One round: propose, sign or publish.  Returns what was done."""
        from nacl.signing import VerifyKey

        from mesh.control import open_admission as _OA
        from mesh.control.client import Cmp, Delete, Put

        part = _partition(self.run_id)
        cur = read_census(self._store, self._ro)
        self.last_census = cur
        now = int(self._clock_ms())
        nepoch = cur.epoch + 1
        pkey = part.key(f"{PREFIX_CENSUS_PROPOSAL}{nepoch}")
        prow, _rev = self._store.get(pkey)
        if prow is None:
            if cur.epoch > 0 and now < cur.issued_at_ms + self.rule.epoch_s * 1000:
                return "idle"
            counted, relays = self._counter()
            self.last_count = (int(counted), int(relays))
            plan = Census(self.run_id, nepoch, next_learners(cur.learners, counted) if cur.epoch > 0 else int(counted),
                          cur.learners, now)
            res = self._store.txn([Cmp(pkey, "CREATE", "EQUAL", 0)], [Put(pkey, cbor.encode(plan.payload()))])
            if getattr(res, "succeeded", False):
                self.proposed += 1
                return "proposed"
            return "lost_proposal_race"
        try:
            nxt = census_from_payload(cbor.decode(prow.value), run_id=self.run_id)
            counted, relays = self._counter()
            self.last_count = (int(counted), int(relays))
            why = census_is_justified(cur, nxt, counted=counted, now_ms=now, epoch_s=self.rule.epoch_s,
                                      max_skew_ms=self._max_skew_ms)
        except CensusError as exc:
            nxt, why = None, exc.reason
        if why:
            self.last_refusal = why
            self.refused[why] = self.refused.get(why, 0) + 1
            first = self._proposal_seen.setdefault(int(prow.mod_revision), time.monotonic())
            if len(self._proposal_seen) > 64:
                self._proposal_seen = {int(prow.mod_revision): first}
            if time.monotonic() - first >= self._proposal_timeout_s:
                # A proposal this validator will not sign must not block the next one for ever.
                self._store.txn([Cmp(pkey, "MOD", "EQUAL", int(prow.mod_revision))], [Delete(pkey)])
                return "removed_unjustified_proposal"
            return "refused_proposal"
        payload = nxt.payload()
        sig_prefix = part.key(f"{PREFIX_CENSUS_SIG}{nepoch}/")
        skey = sig_prefix + self.validator_id
        sig = _OA.sign_partial(DOMAIN_CENSUS, payload, validator_seed=self._seed)
        srow, _rev = self._store.get(skey)
        if srow is None or bytes(srow.value) != sig:
            self._store.txn([], [Put(skey, sig)])
            self.signed += 1
        rows, _rev = self._store.range_prefix(sig_prefix, page=64)
        partial: dict[str, bytes] = {}
        vmap, _threshold, _policy = _OA.validator_map(self._ro)
        msg = DOMAIN_CENSUS + cbor.encode(payload)
        for row in rows:
            vid = row.key.rsplit("/", 1)[-1]
            if vid not in vmap or len(row.value) != 64:
                continue
            try:
                VerifyKey(vmap[vid]).verify(msg, bytes(row.value))
            except Exception:  # noqa: BLE001
                continue
            partial[vid] = bytes(row.value)
        if len(partial) < self._threshold:
            return "signed_waiting_for_quorum"
        envelope = _OA.assemble_quorum_envelope(self._ro, DOMAIN_CENSUS, payload, partial)
        ckey = part.key(KEY_CENSUS)
        compare = Cmp(ckey, "MOD", "EQUAL", int(cur.mod_revision)) if cur.mod_revision else Cmp(ckey, "CREATE", "EQUAL", 0)
        res = self._store.txn(
            [compare],
            [Put(ckey, envelope), Delete(pkey),
             Delete(sig_prefix, range_end=part.key(f"{PREFIX_CENSUS_SIG}{nepoch}0"))],
        )
        if getattr(res, "succeeded", False):
            self.published += 1
            self.last_census = nxt
            return "published"
        return "lost_publish_race"


def expected_cohort(rule: CensusPolicy, learners: int, live: int, widen: int = 0) -> float:
    """Expected members among ``live`` learners when the census says ``learners`` (for reports)."""
    if cohort_is_everyone(rule, learners, widen):
        return float(live)
    return float(live) * (rule.sample_k * rule.oversample_milli * (1 << widen)) / (1000.0 * learners)


def census_summary(rule: CensusPolicy | None, census: Census | None) -> dict[str, Any]:
    if rule is None:
        return {"census": False}
    c = census or Census("")
    return {"census": True, "sample_k": rule.sample_k, "oversample_milli": rule.oversample_milli,
            "redraw_epochs": rule.redraw_epochs, "epoch_s": rule.epoch_s, "census_epoch": int(c.epoch),
            "census_learners": int(c.learners),
            "everyone": bool(cohort_is_everyone(rule, c.learners, 0)) if c.epoch > 0 else True}


__all__: Sequence[str] = (
    "Census", "CensusAssigner", "CensusError", "CensusPolicy", "CensusView", "LearnerCohortBook", "SlotCohortBook",
    "census_policy", "cohort_member", "cohort_is_everyone", "epochs_until_everyone", "read_census",
    "verify_census_bytes", "widen_steps",
)
