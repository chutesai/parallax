"""Attestation classes in the merges: which class each contributor is, and the sealed ceilings applied.

The update guards call ``ClassCeilings.cap`` on a cohort's weights (after their own young-identity cap, with
the same cohort-cap function: see ``mesh.control.attestation.cap_class_weight_shares``). A contributor's
class is the one in its COMMITTED admission record, read from the control store and verified against the
validator quorum here: never the learner's word, never a relay's.

Sealed-off behaviour: ``ceilings_for_run`` returns None when the run object does not seal ``attestation``,
and every hook in the guards is ``if x is not None``.
"""
from __future__ import annotations

import collections
import hashlib
import logging
import threading
import time
from typing import Any, Mapping

from mesh.control import attestation as A

log = logging.getLogger("mesh.attestation")

UNCLASSIFIED = "unclassified"      # an identity no home or owner linked to an admitted participant
UNVERIFIED = "unverified"          # a linked participant whose admission record cannot be read and verified now
REVOKED = "revoked"                # a linked participant whose release or device is revoked
REFUSED_STATES = (UNVERIFIED, REVOKED)
CLASS_TTL_S = 60.0
MAX_IDENTITIES = 65536


class ClassDirectory:
    """participant id -> attestation class, from committed admission records."""

    def __init__(self, run_object: Mapping[str, Any]) -> None:
        self.ro = dict(run_object)
        self.store: Any = None
        self._lock = threading.Lock()
        self._by_pid: "collections.OrderedDict[str, tuple[dict, float]]" = collections.OrderedDict()
        self.read_failures = 0
        self.revocation_poll_s = 2.0
        self.clock_ms = lambda: int(time.time() * 1000)
        self._revocations: Any = None

    def attach_store(self, store: Any) -> None:
        if store is not None:
            self.store = store

    def _revoked(self, ref: Mapping[str, Any]) -> bool:
        """Is this record's release or device revoked by the statement in the store now? The statement is
        read at most every ``revocation_poll_s``; a revocation, once seen, stays (the highest epoch wins)."""
        if self.store is None:
            return False
        if self._revocations is None:
            from mesh.control import schema as S
            from mesh.control.attestation_service import _RevocationPoller
            self._revocations = _RevocationPoller(self.ro, self.store, S.Partition(str(self.ro["run_id"]), "members"),
                                                  min_interval_s=self.revocation_poll_s)
        self._revocations.min_interval_s = float(self.revocation_poll_s)
        try:
            self._revocations.refresh().check(ref)
        except A.AttestationRefused as exc:
            if exc.reason == "attest_revocation_unreadable":
                raise                   # not "revoked": nothing is known yet (the lookup answers ``unverified``)
            return True
        return False

    def device_of(self, pid: str) -> bytes | None:
        """The device identity in the participant's verified record (from the last ``lookup``), or None."""
        with self._lock:
            held = self._by_pid.get(pid)
        dev = None if held is None else held[0].get("device")
        return bytes(dev) if isinstance(dev, (bytes, bytearray)) and bytes(dev) != A.ZERO32 else None

    def lookup(self, pid: str) -> tuple[str, str]:
        """(class, first 16 hex of the release digest) of an admitted participant, from its committed and
        quorum-verified admission record. Two answers are not classes and mean "do not merge":
        (``unverified``, "") when no record can be read and verified now and none was verified before (a
        failure is never remembered as an answer), and (``revoked``, release) when the record's release or
        device is revoked (checked at every lookup, not only when the record is read again)."""
        now = time.monotonic()
        now_ms = int(self.clock_ms())
        with self._lock:
            held = self._by_pid.get(pid)
        if held is not None and now_ms > held[0]["_expires_at_ms"]:
            with self._lock:
                self._by_pid.pop(pid, None)
            held = None                             # the record it came from has run out: read again
        ref = held[0] if held is not None and now - held[1] < CLASS_TTL_S else None
        if ref is None:
            try:
                if self.store is None:
                    raise RuntimeError("no control store attached")
                from mesh.control import open_admission as OA
                from mesh.control import schema as S
                part = S.Partition(str(self.ro["run_id"]), "members")
                row, _rev = self.store.get(part.key(S.rest(OA.PREFIX_ADMIT, pid)))
                if row is None:
                    with self._lock:
                        self._by_pid.pop(pid, None)
                    return UNVERIFIED, ""           # no record: not admitted now
                rec = OA.verify_admission_record(bytes(row.value), run_object=self.ro, participant_id=pid,
                                                 check_expiry=False)
                if now_ms > int(rec["expires_at_ms"]):
                    with self._lock:
                        self._by_pid.pop(pid, None)
                    return UNVERIFIED, ""           # the record ran out: not admitted now
                ref = dict(A.decode_ref(rec.get("attestation_ref")), _expires_at_ms=int(rec["expires_at_ms"]))
                with self._lock:
                    self._by_pid[pid] = (ref, now)
                    self._by_pid.move_to_end(pid)
                    while len(self._by_pid) > MAX_IDENTITIES:
                        self._by_pid.popitem(last=False)
            except Exception as exc:  # noqa: BLE001
                self.read_failures += 1
                log.warning("attestation class of %s not read: %s", pid[:16], exc)
                if held is None:
                    return UNVERIFIED, ""
                ref = held[0]                       # the last VERIFIED answer stands while the store is away
        rel = bytes(ref["release"]).hex()[:16]
        try:
            if self._revoked(ref):
                return REVOKED, rel
        except A.AttestationRefused as exc:
            # the revocation statement has never been read here: no class can be vouched for yet
            self.read_failures += 1
            log.warning("attestation class of %s not given: %s", pid[:16], exc)
            return UNVERIFIED, ""
        return str(ref["class"]), rel


class ClassCeilings:
    """One lane's ("trunk" or "expert") ceilings, the contributors it has been told about, and what it saw."""

    def __init__(self, run_object: Mapping[str, Any], lane: str, directory: ClassDirectory | None = None) -> None:
        self.policy = A.optional(run_object)
        self.lane = lane
        self.directory = directory or ClassDirectory(run_object)
        self.ceilings, self.contributor_caps = A.ceilings_for(self.policy, lane)
        self.when_alone = str(self.policy.get("ceiling_when_alone", "allow"))
        self._lock = threading.Lock()
        self._pid_of: "collections.OrderedDict[str, str]" = collections.OrderedDict()
        self.counters: collections.Counter = collections.Counter()
        self.last: dict[str, Any] = {}
        self.alarms: collections.deque = collections.deque(maxlen=64)
        self.max_share_ppm: dict[str, int] = {}
        self._stats_logged = 0.0
        # one status line at most this often (and at once for a merge over a ceiling)
        self.stats_interval_s = max(2.0, min(30.0, A.periods(self.policy)[0] / 2000.0))

    def attach_store(self, store: Any) -> None:
        self.directory.attach_store(store)

    def note_identity(self, participant_id: str, identity: Any) -> None:
        """The home / owner authenticated ``identity`` (a trunk node id, an expert composer id) as this
        admitted participant."""
        with self._lock:
            self._pid_of[str(identity)] = str(participant_id)
            self._pid_of.move_to_end(str(identity))
            while len(self._pid_of) > MAX_IDENTITIES:
                self._pid_of.popitem(last=False)

    def class_of(self, identity: Any) -> tuple[str, str]:
        with self._lock:
            pid = self._pid_of.get(str(identity))
        if pid is None:
            # Nobody linked this identity to an admitted participant. A home links every sender it
            # authenticated (learners and founding members alike) before the merge, so this is a contributor
            # that came in some other way: it is treated as class ``none`` (the run's ceiling for no
            # evidence; never merged where the run does not admit ``none``) and reported by this name.
            return UNCLASSIFIED, ""
        return self.directory.lookup(pid)

    def cap(self, weights: Mapping[str, float], identity_of: Mapping[str, Any], *, where: Any = None,
            by_count: bool = False) -> dict[str, float]:
        """Apply the sealed ceilings to one cohort. ``weights``: key -> weight; ``identity_of``: key ->
        the contributor's identity. Returns the weights to use (a contributor left out is absent). With
        ``by_count`` the ceiling is a share of the NUMBER of contributors (for an aggregation that ignores
        weights). Counts, remembers and logs what it saw."""
        classes: dict[str, str] = {}
        releases: collections.Counter = collections.Counter()
        refused: dict[str, str] = {}
        unregistered: set[str] = set()
        for k in weights:
            cls, rel = self.class_of(identity_of.get(k, k))
            releases[f"{cls}|{rel}"] += 1
            if cls in REFUSED_STATES:
                refused[k] = cls
                continue
            if cls == UNCLASSIFIED:
                unregistered.add(k)
                cls = A.CLASS_NONE
            classes[k] = cls
        # who keeps a place under a contributor cap is drawn from the cohort's own name (lane, round,
        # fragment or item): the same at every home, different in every cohort
        seed = hashlib.sha256(b"mesh-class-cap/1\x00" + f"{self.lane}|{where!r}".encode()).digest()
        # one device, one contributor: the admission holds a device to one participant at a time; should two
        # hardware-class participants of one device meet in a cohort all the same, one of them is merged
        by_device: dict[bytes, list[str]] = {}
        device_of = getattr(self.directory, "device_of", None)
        if device_of is not None:
            for k, cls in classes.items():
                if cls not in (A.CLASS_MEASURED_TPM, A.CLASS_ENCLAVE_KEY) or float(weights.get(k, 0.0)) <= 0.0:
                    continue
                with self._lock:
                    pid = self._pid_of.get(str(identity_of.get(k, k)))
                dev = device_of(pid) if pid is not None else None
                if dev is not None:
                    by_device.setdefault(dev, []).append(k)
        for members in by_device.values():
            for k in A._cap_order(members, seed)[1:]:
                refused[k] = "device_shared"
                classes.pop(k, None)
        if refused:
            # not merged: no verified admission record now, a revoked release or device, a shared device
            weights = {k: v for k, v in weights.items() if k not in refused}
        if by_count:
            kept, report = A.cap_class_contributor_counts(
                [k for k, v in weights.items() if float(v) > 0.0], classes, self.ceilings,
                max_contributors=self.contributor_caps, when_alone=self.when_alone, order_seed=seed)
            out = {k: float(weights[k]) for k in kept}
        else:
            out, report = A.cap_class_weight_shares(weights, classes, self.ceilings,
                                                    max_contributors=self.contributor_caps, when_alone=self.when_alone,
                                                    order_seed=seed)
        total = sum(out.values())
        unclassified = sum(v for k, v in out.items() if k in unregistered)
        non_attested = sum(v for k, v in out.items() if classes.get(k) in (A.CLASS_SOFTWARE, A.CLASS_NONE))
        report.update({
            "lane": self.lane, "where": where, "contributors": len(weights), "composition": dict(releases),
            "by_count": bool(by_count), "refused": {str(k): v for k, v in refused.items()},
            "unclassified_ppm": int(round(unclassified / total * A.PPM)) if total > 0 else 0,
            "non_attested_ppm": int(round(non_attested / total * A.PPM)) if total > 0 else 0,
            "ceilings_ppm": {c: p for c, p in self.ceilings.items() if c in self.policy["classes"]},
        })
        with self._lock:
            self.counters["cohorts"] += 1
            for why in refused.values():
                self.counters[f"contributors_refused:{why}"] += 1
            if report["dropped"]:
                self.counters["contributors_dropped"] += len(report["dropped"])
            if refused or any(abs(out.get(k, 0.0) - float(v)) > 1e-12 * max(1.0, abs(float(v))) for k, v in weights.items()):
                self.counters["cohorts_capped"] += 1
            if report["exceeded"]:
                self.counters["ceiling_exceeded"] += 1
                self.alarms.append({"at_ms": int(time.time() * 1000), "where": where, "exceeded": report["exceeded"],
                                    "shares_ppm": report["shares_ppm"], "alone": report["alone"]})
            self.last = report
            for c, v in report["shares_ppm"].items():
                if v > self.max_share_ppm.get(c, 0):
                    self.max_share_ppm[c] = int(v)
            now = time.monotonic()
            emit = bool(report["exceeded"]) or now - self._stats_logged >= self.stats_interval_s
            if emit:
                self._stats_logged = now
                line = {"lane": self.lane, "t_ms": int(time.time() * 1000), "counters": dict(self.counters),
                        "max_share_ppm": dict(self.max_share_ppm), "ceilings_ppm": report["ceilings_ppm"],
                        "last": {k: report[k] for k in ("where", "shares_ppm", "exceeded", "alone", "contributors",
                                                        "composition", "non_attested_ppm", "unclassified_ppm",
                                                        "refused")}}
        if emit:
            # what the status tooling and the health watcher read from a home's or an owner host's log
            import json as _json
            log.warning("ATTEST_MERGE_STATS %s", _json.dumps(line, sort_keys=True, default=str))
        if report["exceeded"]:
            # THE ALARM: the realised share of a class in this merge is over its sealed ceiling. With
            # ceiling_when_alone "allow" this happens when no weight of an uncapped class was in the cohort.
            log.error("ATTESTATION_CEILING_EXCEEDED lane=%s where=%s classes=%s shares_ppm=%s ceilings_ppm=%s alone=%s",
                      self.lane, where, report["exceeded"], report["shares_ppm"], report["ceilings_ppm"], report["alone"])
        return out

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"lane": self.lane, "counters": dict(self.counters), "last": dict(self.last),
                    "max_share_ppm": dict(self.max_share_ppm),
                    "alarms": list(self.alarms), "class_read_failures": self.directory.read_failures,
                    "ceilings_ppm": {c: p for c, p in self.ceilings.items() if c in self.policy["classes"]}}


_REGISTRY: dict[tuple[str, str], ClassCeilings] = {}
_REGISTRY_LOCK = threading.Lock()


def ceilings_for_run(run_object: Mapping[str, Any] | None, lane: str) -> ClassCeilings | None:
    """The ceilings of ``lane`` for this run in this process (one object per run and lane, so whoever
    authenticates contributors and whoever merges talk to the same one). None: attestation is not sealed."""
    if A.optional(run_object) is None:
        return None
    key = (str(run_object.get("run_id", "")), lane)
    with _REGISTRY_LOCK:
        obj = _REGISTRY.get(key)
        if obj is None:
            obj = _REGISTRY[key] = ClassCeilings(run_object, lane)
        return obj


def note_expert_composer(verifier: Any, participant_id: Any, composer_id: int) -> None:
    """Expert lane: an owner's evidence guard established that ``composer_id`` is this admitted participant
    (its verifier holds the run object and the control store)."""
    ro = getattr(verifier, "ro", None)
    cc = ceilings_for_run(ro, "expert") if isinstance(ro, dict) else None
    if cc is not None and participant_id:
        cc.attach_store(getattr(verifier, "store", None))
        cc.note_identity(str(participant_id), int(composer_id))


def checker_view(run_object: Mapping[str, Any], store: Any) -> dict[str, Any] | None:
    """What an independent trunk checker is given for a run that seals attestation
    (mesh.participant.backends.synthetic.independent_oracle.verify_fleet_independent, ``attestation``): the
    sealed trunk ceilings as shares, and the class of every admitted node read from the committed admission
    records, each verified against the validator quorum. None: the run does not seal attestation."""
    policy = A.optional(run_object)
    if policy is None:
        return None
    from mesh.control import open_admission as OA
    from mesh.control import schema as S
    from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey
    ceilings, _caps = A.ceilings_for(policy, "trunk")
    part = S.Partition(str(run_object["run_id"]), "members")
    class_of_node: dict[int, str] = {}
    rows, _rev = store.range_prefix(part.key(OA.PREFIX_ADMIT + "/"))
    for row in rows:
        try:
            rec = OA.verify_admission_record(bytes(row.value), run_object=dict(run_object), check_expiry=False)
        except Exception:  # noqa: BLE001
            continue
        class_of_node[int(node_id_for_pubkey(bytes(rec["node_pubkey"])))] = A.class_of_record(rec)
    return {"ceilings": {c: p / A.PPM for c, p in ceilings.items() if c in policy["classes"]},
            "when_alone": str(policy.get("ceiling_when_alone", "allow")), "class_of_node": class_of_node}
