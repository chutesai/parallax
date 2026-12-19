"""R2 rollout controllers with explicit legacy and mounted boundaries.

RolloutController retains the original draft learner fixtures. The mounted
controller borrows an existing real election, journals each order intent with
lineage/policy/leader/predecessor CAS, and serializes learners then owners.
Agents require authenticated exact drain before native replacement. Policy
publication always comes from signed committed PolicyCopy, never local state.
R-UP is one in flight/one canary/120 seconds; unsealed shorter CPU windows and
the missing production health seal remain explicitly incomplete.
"""

from __future__ import annotations

from dataclasses import dataclass

from mesh.control import schema as S
from mesh.control import txn as T
from mesh.wire import cbor
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D

# B1.7 ppm type: schema rejects a value above this. It is the unit, not a size.
_PPM = 1_000_000

_PHASES = (
    "start",
    "canary",
    "canary_observe",
    "waves",
    "wave_wait",
    "aborting",
    "completed",
    "aborted",
    "paused",
)
_QUIET = frozenset({"completed", "aborted", "paused"})

_ROLLOUT_KEYS = (
    "canary_count",
    "small_fleet_threshold",
    "small_fleet_canary_count",
    "health_window_tokens",
    "max_inflight_ppm",
    "wave_min",
    "protocol_version",
    "protocol_span",
)


def leader_key(run_id: str, partition: str = "0") -> str:
    """Election suffix ``svc/rollout/<partition>``. J mounts it; R2 only names it."""
    return S.svc_key("rollout", S.Partition(run_id, "services", partition))


def mount_election(runtime=None):
    """Borrow composition's existing election. Never create a second owner."""
    if runtime is not None:
        election = runtime.elections.get(("services", "rollout"))
        if election is not None and election.svc_suffix == leader_key(runtime.binding["run_id"]):
            return election
    return T.Outcome(
        D.RETRY_UNAVAILABLE if runtime is not None else D.REFUSED_STATE,
        detail="composition must expose its sole svc/rollout election",
    )


@dataclass(frozen=True)
class RolloutParams:
    """Run-object rollout block plus sealed ``m_min``. No defaults."""

    canary_count: int
    small_fleet_threshold: int
    small_fleet_canary_count: int
    health_window_tokens: int
    max_inflight_ppm: int
    wave_min: int
    protocol_version: int
    protocol_span: int
    m_min: int

    @staticmethod
    def from_run_object(run_object: dict) -> "RolloutParams":
        """Bind the draft block. A missing key is ``MISSING_FIELD``.

        FIXTURE-ONLY until contract v2: a sealed Stage 1 ``RUN_OBJECT`` rejects
        the ``rollout`` key as ``UNKNOWN_FIELD``. Callers pass the draft document,
        not ``RUN_OBJECT.validate`` output.
        """
        if not isinstance(run_object, dict):
            raise DynError(D.RECORD_REJECTED, "run object is not a map")
        if "m_min" not in run_object:
            raise DynError(D.MISSING_FIELD, "run object.m_min")
        block = run_object.get("rollout")
        if not isinstance(block, dict):
            raise DynError(D.MISSING_FIELD, "run object.rollout")
        extra = set(block) - set(_ROLLOUT_KEYS)
        if extra:
            raise DynError(D.UNKNOWN_FIELD, f"rollout has {sorted(extra)}")
        missing = [key for key in _ROLLOUT_KEYS if key not in block]
        if missing:
            raise DynError(D.MISSING_FIELD, f"rollout lacks {missing}")
        values = {key: _uint(block[key], f"rollout.{key}") for key in _ROLLOUT_KEYS}
        values["m_min"] = _uint(run_object["m_min"], "m_min")
        if values["canary_count"] < 1 or values["small_fleet_canary_count"] < 1:
            raise DynError(D.RECORD_REJECTED, "canary counts must be >= 1")
        if values["small_fleet_threshold"] < 1 or values["wave_min"] < 1:
            raise DynError(D.RECORD_REJECTED, "threshold and wave_min must be >= 1")
        if values["health_window_tokens"] < 1:
            raise DynError(D.RECORD_REJECTED, "health_window_tokens must be >= 1")
        if not 1 <= values["max_inflight_ppm"] <= _PPM:
            raise DynError(D.RECORD_REJECTED, "max_inflight_ppm must be inside the ppm unit")
        if values["protocol_version"] < 1:
            raise DynError(D.RECORD_REJECTED, "protocol_version must be >= 1")
        # B6.1.1: the served interval is [min, min] or [min, min+1].
        if values["protocol_span"] not in (0, 1):
            raise DynError(D.RECORD_REJECTED, "protocol_span must be 0 or 1 (B6.1.1)")
        return RolloutParams(**values)

    def inflight_cap(self, n: int) -> int:
        """Ceil of ``max_inflight_ppm`` of ``n``. Negative when ``wave_min`` exceeds it.

        [RULING-PENDING R-2] The fraction is the run-object field. The divisor is
        the ppm unit.
        """
        n = int(n)
        if n <= 0:
            return 0
        cap = (n * self.max_inflight_ppm + _PPM - 1) // _PPM
        if cap > n:
            cap = n
        if cap < self.wave_min:
            return -1
        return cap

    def canary_size(self, n_learners: int) -> int:
        """df-rollout small-fleet cut, then the in-flight cap. Never above the cap."""
        n = int(n_learners)
        if n <= 0:
            return 0
        raw = self.small_fleet_canary_count if n < self.small_fleet_threshold else self.canary_count
        cap = self.inflight_cap(n)
        if cap < 0:
            return -1
        return min(raw, n, cap)


def _uint(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= 1 << 64:
        raise DynError(D.RECORD_REJECTED, f"{name} must be a uint")
    return value


def _digest(value, name: str) -> bytes:
    if not isinstance(value, (bytes, bytearray)) or len(value) != 32:
        raise DynError(D.RECORD_REJECTED, f"{name} must be a 32-byte digest")
    return bytes(value)


@dataclass(frozen=True)
class RolloutOrder:
    """A drain issued for one learner. ``upgrade`` is not an order kind yet (H ask).

    ``order_seq`` is the T-45 sequence for this logical drain. A retry submits
    the same sequence so a lost reply cannot mint the next order.
    """

    participant_id: str
    action: str
    boundary_token: int
    target_digest: bytes
    reason: str
    order_seq: int | None = None


@dataclass(frozen=True)
class Node:
    node_id: str
    digest: bytes


def _package_rows(rows: list[dict]) -> list[dict]:
    return cbor.sorted_iarray(rows, ("digest",))


def _entry(digest: bytes, valid_from: int) -> dict:
    S._package_entry_validate({"digest": digest, "valid_from_token": valid_from})
    return {"digest": digest, "valid_from_token": valid_from}


ROLLOUT_RECORD = S.Schema(
    "rollout-record",
    (
        S.F("v", S.UINT),
        *S.context_fields(),
        S.F("rollout_id", S.HEX32),
        S.F("record_seq", S.UINT),
        S.F("phase", S.TSTR, choices=_PHASES),
        S.F("digest_n", S.DIGEST),
        S.F("digest_next", S.DIGEST),
        S.F("next_valid_from_token", S.UINT),
        S.F("retired", S.BOOL),
        S.F("protocol_version_min", S.UINT),
        S.F("protocol_version_max", S.UINT),
        S.F(
            "packages",
            S.ARRAY,
            elem=S.Field("packages[]", S.MAP, check=S._package_entry_validate),
            iarray=("digest",),
        ),
        S.F("term", S.UINT),
    ),
)


def record_suffix(rollout_id: str) -> str:
    return S.rest("rollout", rollout_id)


class RolloutController:
    """One rollout. ``step`` does one node action or one wait check. It does not sleep.

    ``leader=False`` is the unmounted election: every effect is ``RETRY_NOT_LEADER``.
    Tests that pass ``leader=True`` are fixture-only until J mounts ``svc/rollout``.
    """

    def __init__(
        self,
        *,
        params: RolloutParams,
        rollout_id: str,
        binding: dict,
        digest_n: bytes,
        digest_next: bytes,
        next_valid_from_token: int,
        fleet,
        actions,
        health,
        clock,
        leader: bool = False,
        order_sink=None,
    ):
        if not S.ids.is_hex32(rollout_id):
            raise DynError(D.RECORD_REJECTED, "rollout_id must be 32 lowercase hex")
        self.params = params
        self.rollout_id = rollout_id
        # Keep v. Txn.lineage encodes LINEAGE_BINDING, which requires it.
        self.binding = S.LINEAGE_BINDING.validate(dict(binding, v=1))
        self.digest_n = _digest(digest_n, "digest_n")
        self.digest_next = _digest(digest_next, "digest_next")
        if self.digest_n == self.digest_next:
            raise DynError(D.RECORD_REJECTED, "digest N and N+1 must differ")
        self.next_valid_from = _uint(next_valid_from_token, "next_valid_from_token")
        self.fleet = fleet
        self.actions = actions
        self.health = health
        self.clock = clock
        self.leader = bool(leader)
        self.order_sink = order_sink or (lambda _order: T.Outcome(D.OK))
        self.phase = "start"
        self.waiting = ""
        self.orders: list[RolloutOrder] = []
        self.frozen_blocks: tuple = ()
        self.run_status = None
        self.owners_touched = False
        self.excluded: list[str] = []
        self._pending_canary: list[str] = []
        self._pending_wave: list[str] = []
        self._wave: list[str] = []
        self._wave_left: list[str] = []
        self._completed: list[dict] = []
        self._abort_queue: list[str] = []
        self._seen: set[str] = set()
        self._done: set[str] = set()
        self.digests: dict[str, bytes] = {}
        self._owners: dict[str, bytes] = {}
        self._drains: set[tuple] = set()
        self._abort_boundary: dict[str, int] = {}
        self._issued_seq: dict[tuple, int] = {}
        self._next_seq: dict[str, int] = {}
        self._sink_failure: T.Outcome | None = None
        self._observe_from: int | None = None
        self._wait_from: int | None = None
        self._retired = False
        self._only_n = True
        self._record_seq = 0
        self._published: tuple | None = None
        self.owner_drift = False
        self._cap = 0
        self._paused_from = "start"

    def request_owner_wave(self, mounted=None) -> T.Outcome:
        """Owner upgrades wait on I handoff. This arm does not start them."""
        if type(mounted) is MountedRolloutController:
            return mounted.request_owner_wave()
        return T.Outcome(
            D.REFUSED_STATE,
            detail="owner wave is not in the learner arm (REFUSED_STATE)",
        )

    def upgrade_order(self, mounted=None, **kwargs) -> T.Outcome:
        """``upgrade`` is not in ``KNOWN_ORDER_ACTIONS``. H has to add it."""
        if type(mounted) is MountedRolloutController:
            return mounted.upgrade_order(**kwargs)
        return T.Outcome(
            D.REFUSED_STATE,
            detail="upgrade order kind is an H ask; the learner arm issues drain",
        )

    def publication(self) -> dict:
        if self._retired:
            rows = [_entry(self.digest_next, self.next_valid_from)]
            span = self.params.protocol_span
        elif self._only_n:
            rows = [_entry(self.digest_n, 0)]
            span = 0
        else:
            rows = [
                _entry(self.digest_n, 0),
                _entry(self.digest_next, self.next_valid_from),
            ]
            span = self.params.protocol_span
        low = self.params.protocol_version
        high = low + span
        return {
            "phase": self.phase,
            "packages": _package_rows(rows),
            "protocol_version_min": low,
            "protocol_version_max": high,
            "retired": self._retired,
            "next_valid_from_token": self.next_valid_from,
        }

    def package_digests(self) -> set[bytes]:
        return {row["digest"] for row in self.publication()["packages"]}

    def managed_learners(self) -> dict[str, bytes]:
        return {node_id: digest for node_id, digest in self.digests.items() if node_id not in self._owners}

    def step(self) -> T.Outcome:
        if not self.leader:
            return T.Outcome(D.RETRY_NOT_LEADER, detail="svc/rollout is not mounted")
        if self.owner_drift:
            return T.Outcome(D.REFUSED_STATE, detail="an owner digest changed")
        if self.phase != "aborting":
            drifted = self._note_owners()
            if drifted:
                self.owner_drift = True
                return T.Outcome(D.REFUSED_STATE, detail="an owner digest changed")
            # A finished rollout does not re-open because an owner left.
            if self.phase not in ("completed", "aborted") and self._owner_count() < self.params.m_min:
                if self.phase != "paused":
                    self._paused_from = self.phase
                self.phase = "paused"
                self.waiting = "owner_floor"
                return T.Outcome(D.OK, detail="owner floor; no owner touched")
        if self.phase in _QUIET:
            self._sync_joiners()
            outside = self._outside()
            if outside:
                return T.Outcome(D.REFUSED_STATE, detail=f"learner outside the package set: {outside}")
            return T.Outcome(D.OK, detail=self.phase)
        if self.phase == "start":
            return self._step_start()
        self._sync_joiners()
        if self.phase == "aborting":
            return self._step_abort()
        if self.phase == "canary":
            return self._step_canary()
        if self.phase == "canary_observe":
            return self._step_observe()
        if self.phase == "waves":
            return self._step_waves()
        if self.phase == "wave_wait":
            return self._step_wave_wait()
        return T.Outcome(D.REFUSED_STATE, detail=f"unknown phase {self.phase}")

    def abort(self) -> T.Outcome:
        """Reverse learners that reached N+1. Owners are not in the queue.

        [DECISION] A health-window breach aborts. df-rollout paused instead.
        AT-32b.4 requires the fleet to return to N, with no FROZEN block.
        """
        if not self.leader:
            return T.Outcome(D.RETRY_NOT_LEADER, detail="svc/rollout is not mounted")
        if self.phase in ("aborting", "aborted"):
            return T.Outcome(D.OK, detail=self.phase)
        if self.phase == "start":
            self.phase = "aborted"
            self._only_n = True
            self._retired = False
            self.waiting = ""
            return T.Outcome(D.OK, detail="aborted")
        # [DECISION] The reverse queue is every live learner reporting N+1,
        # not only nodes this controller restarted. A joiner that arrived
        # already on N+1 is still on N+1 and must return to N before the
        # publication drops N+1.
        self._abort_queue = self._abort_targets()
        self._pending_canary.clear()
        self._pending_wave.clear()
        self._wave_left.clear()
        self.phase = "aborting"
        self.waiting = ""
        self._only_n = False
        self._retired = False
        return self._step_abort()

    def resume_after_floor(self) -> T.Outcome:
        """Leave an owner-floor pause once ``m_min`` holds again. Not an owner upgrade."""
        if not self.leader:
            return T.Outcome(D.RETRY_NOT_LEADER, detail="svc/rollout is not mounted")
        if self.phase != "paused":
            return T.Outcome(D.REFUSED_STATE, detail="not paused")
        if self._owner_count() < self.params.m_min:
            return T.Outcome(D.OK, detail="owner floor")
        restored = self._paused_from if self._seen else "start"
        if restored not in _PHASES or restored == "paused":
            restored = "canary" if self._seen else "start"
        # [DECISION] A pause at start has not planned a wave. A quiet step
        # while paused can observe learners. Restoring start forgets that
        # observation so the plan step does not skip them and retire N.
        if restored == "start":
            self._seen.clear()
            self.digests.clear()
            self.excluded.clear()
            self._done.clear()
            self._pending_canary.clear()
            self._pending_wave.clear()
            self._wave_left.clear()
            self._completed.clear()
        self.phase = restored
        self.waiting = ""
        return T.Outcome(D.OK, detail=self.phase)

    def record_body(self) -> dict:
        pub = self.publication()
        seq = self._record_seq or 1
        body = {
            "v": 1,
            **self.binding,
            "rollout_id": self.rollout_id,
            "record_seq": seq,
            "phase": self.phase if self.phase in _PHASES else "start",
            "digest_n": self.digest_n,
            "digest_next": self.digest_next,
            "next_valid_from_token": self.next_valid_from,
            "retired": self._retired,
            "protocol_version_min": pub["protocol_version_min"],
            "protocol_version_max": pub["protocol_version_max"],
            "packages": pub["packages"],
            "term": seq,
        }
        return ROLLOUT_RECORD.validate(body)

    def persist(self, store) -> T.Outcome:
        """Commit the current publication. Same bytes replay; a new publication bumps seq.

        The sequence advances only after the commit is accepted. A failed
        commit leaves the previous sequence in place so the next attempt
        retries that publication instead of skipping a record.
        """
        if not self.leader:
            return T.Outcome(D.RETRY_NOT_LEADER, detail="svc/rollout is not mounted")
        pub = self.publication()
        key = (
            pub["phase"],
            pub["retired"],
            pub["protocol_version_min"],
            pub["protocol_version_max"],
            tuple((row["digest"], row["valid_from_token"]) for row in pub["packages"]),
        )
        bump = key != self._published
        seq = (self._record_seq + 1) if bump else (self._record_seq or 1)
        saved_seq, saved_key = self._record_seq, self._published
        self._record_seq = seq
        self._published = key
        try:
            outcome = self._commit_record(store)
        except Exception:
            self._record_seq = saved_seq
            self._published = saved_key
            raise
        if not outcome.ok:
            self._record_seq = saved_seq
            self._published = saved_key
        return outcome

    def _commit_record(self, store) -> T.Outcome:
        body = self.record_body()
        encoded = ROLLOUT_RECORD.encode(body)
        q = T.q_key("rollout", self.rollout_id, self._record_seq)
        phash = T.payload_hash(
            {
                "rollout_id": self.rollout_id,
                "record_seq": self._record_seq,
                "record": encoded,
            }
        )
        partition = S.Partition(self.binding["run_id"], "services", "0")
        suffix = record_suffix(self.rollout_id)
        binding = self.binding

        def build(reads: T.Reads) -> T.Txn:
            lineage = reads.get("lineage")
            if lineage is None or lineage.value != S.LINEAGE_BINDING.encode(binding):
                raise T.Refuse(D.REFUSED_BINDING, "lineage does not match the rollout binding")
            current = reads.get(suffix)
            if current is not None:
                prev = ROLLOUT_RECORD.decode(current.value)
                if prev["record_seq"] == self._record_seq:
                    if current.value != encoded:
                        raise T.Refuse(D.PAYLOAD_FORK, "rollout record bytes changed under one seq")
                elif int(prev["record_seq"]) != self._record_seq - 1:
                    raise T.Refuse(D.REFUSED_PREDECESSOR, "rollout record_seq is not the successor")
            tx = T.Txn(partition)
            tx.lineage(binding)
            tx.row(suffix, current)
            tx.put(suffix, encoded)
            tx.receipt(q, phash, "OK", binding)
            return tx

        def classify(after: T.Reads) -> D | None:
            lineage = after.get("lineage")
            if lineage is None or lineage.value != S.LINEAGE_BINDING.encode(binding):
                return D.REFUSED_BINDING
            return None

        return T.commit(
            store,
            partition,
            q=q,
            phash=phash,
            read_suffixes=["lineage", suffix],
            build=build,
            classify=classify,
        )

    # -- steps -----------------------------------------------------------------

    def _step_start(self) -> T.Outcome:
        learners, _owners = self.fleet()
        eligible = []
        excluded = []
        for node in learners:
            if node.node_id in self._owners or node.node_id in self._seen:
                continue
            digest = _digest(node.digest, node.node_id)
            if digest not in (self.digest_n, self.digest_next):
                excluded.append(node.node_id)
                continue
            eligible.append((node.node_id, digest))
        ids = [node_id for node_id, digest in eligible if digest == self.digest_n]
        done = [node_id for node_id, digest in eligible if digest == self.digest_next]
        cap = self.params.inflight_cap(len(ids) + len(done))
        if cap < 0:
            return T.Outcome(D.REFUSED_LIMIT, detail="wave_min exceeds the in-flight cap")
        canary = self.params.canary_size(len(ids))
        if ids and canary < 1:
            return T.Outcome(D.REFUSED_LIMIT, detail="canary does not fit the in-flight cap")
        for node_id in excluded:
            self._seen.add(node_id)
            self.excluded.append(node_id)
        for node_id, digest in eligible:
            self._seen.add(node_id)
            self.digests[node_id] = digest
            if digest == self.digest_next:
                self._done.add(node_id)
        self._cap = cap
        self._pending_canary = ids[:canary]
        self._pending_wave = ids[canary:]
        self._only_n = False
        self._retired = False
        if self._pending_canary:
            self.phase = "canary"
        elif self._pending_wave:
            self.phase = "waves"
        else:
            return self._complete()
        outside = self._outside()
        if outside:
            return T.Outcome(D.REFUSED_STATE, detail=f"learner outside the package set: {outside}")
        return T.Outcome(D.OK, detail=self.phase)

    def _step_canary(self) -> T.Outcome:
        if not self._pending_canary:
            self._observe_from = int(self.clock())
            self.phase = "canary_observe"
            self.waiting = ""
            return T.Outcome(D.OK, detail="canary_observe")
        node = self._pending_canary[0]
        if not self._advance(node, self.digest_next, "canary"):
            return self._hold()
        self._pending_canary.pop(0)
        return T.Outcome(D.OK, detail="canary")

    def _step_observe(self) -> T.Outcome:
        if not self.health(int(self.clock())):
            return self.abort()
        started = self._observe_from if self._observe_from is not None else int(self.clock())
        self._observe_from = started
        if int(self.clock()) - started < self.params.health_window_tokens:
            self.waiting = "health_window"
            return T.Outcome(D.OK, detail="health_window")
        self.waiting = ""
        self.phase = "waves" if self._pending_wave else "completed"
        if self.phase == "completed":
            return self._complete()
        return T.Outcome(D.OK, detail="waves")

    def _cap_now(self) -> int:
        """In-flight cap from the live learner count. Recomputed per wave.

        [RULING-PENDING R-2] The fraction is the run-object field. A wave that
        was already taken finishes; the next wave uses the new cap.
        """
        learners, _owners = self.fleet()
        n = sum(1 for node in learners if node.node_id not in self._owners)
        return self.params.inflight_cap(n)

    def _step_waves(self) -> T.Outcome:
        if not self._wave_left:
            if not self._pending_wave:
                return self._complete()
            if not self.health(int(self.clock())):
                return self.abort()
            cap = self._cap_now()
            if cap < 1:
                return T.Outcome(D.REFUSED_LIMIT, detail="wave_min exceeds the in-flight cap")
            self._cap = cap
            take = self._pending_wave[:cap]
            self._pending_wave = self._pending_wave[cap:]
            self._wave = list(take)
            self._wave_left = list(take)
        node = self._wave_left[0]
        if not self._advance(node, self.digest_next, "wave"):
            return self._hold()
        self._wave_left.pop(0)
        if self._wave_left:
            return T.Outcome(D.OK, detail="waves")
        if not self.health(int(self.clock())):
            return self.abort()
        if self._pending_wave:
            self._wait_from = int(self.clock())
            self.phase = "wave_wait"
            self.waiting = ""
            return T.Outcome(D.OK, detail="wave_wait")
        return self._complete()

    def _step_wave_wait(self) -> T.Outcome:
        # [DECISION] The inter-wave wait is the same health window. df-rollout
        # had a separate min_interval; R-2 did not name a second duration.
        if not self.health(int(self.clock())):
            return self.abort()
        started = self._wait_from if self._wait_from is not None else int(self.clock())
        self._wait_from = started
        if int(self.clock()) - started < self.params.health_window_tokens:
            self.waiting = "health_window"
            return T.Outcome(D.OK, detail="health_window")
        self.phase = "waves"
        self.waiting = ""
        return T.Outcome(D.OK, detail="waves")

    def _step_abort(self) -> T.Outcome:
        if not self._abort_queue:
            still = self._reporting(self.digest_next)
            if still:
                self._abort_queue = still
                self._only_n = False
                self._retired = False
                return T.Outcome(D.OK, detail="aborting")
            self._only_n = True
            self._retired = False
            self.phase = "aborted"
            self.waiting = ""
            outside = self._outside()
            if outside:
                self._only_n = False
                self.phase = "aborting"
                return T.Outcome(D.REFUSED_STATE, detail=f"learner outside the package set: {outside}")
            return T.Outcome(D.OK, detail="aborted")
        node = self._abort_queue[0]
        if node not in self._live_ids():
            self._abort_queue.pop(0)
            return T.Outcome(D.OK, detail="aborting")
        if not self._advance(node, self.digest_n, "abort"):
            return self._hold()
        self._abort_queue.pop(0)
        return T.Outcome(D.OK, detail="aborting")

    def _complete(self) -> T.Outcome:
        # [RULING-PENDING R-2a] The fixture drops digest N only once every
        # live managed learner reports N+1. A reported return to N is queued
        # again. This is reading B of AT-32b.3, not a ratification. The
        # publication is unchanged when that check fails.
        lingering = self._reporting(self.digest_n)
        if lingering:
            for node in lingering:
                self._done.discard(node)
                if node not in self._pending_wave and node not in self._pending_canary and node not in self._wave_left:
                    self._pending_wave.append(node)
            self._retired = False
            self._only_n = False
            self.phase = "waves"
            self.waiting = ""
            return T.Outcome(D.OK, detail="waves")
        self._retired = True
        self._only_n = False
        self.phase = "completed"
        self.waiting = ""
        outside = self._outside()
        if outside:
            self._retired = False
            self.phase = "waves"
            return T.Outcome(D.REFUSED_STATE, detail=f"learner outside the package set: {outside}")
        return T.Outcome(D.OK, detail="completed")

    def _hold(self) -> T.Outcome:
        failed = self._sink_failure
        if failed is not None:
            return failed
        return T.Outcome(D.OK, detail=self.waiting)

    def _advance(self, node: str, target: bytes, kind: str) -> bool:
        if node in self._owners:
            raise DynError(D.REFUSED_STATE, "refusing to restart an owner")
        self._sink_failure = None
        if target == self.digest_next and int(self.clock()) < self.next_valid_from:
            self.waiting = "valid_from"
            self._drain(node, self.next_valid_from, target)
            return False
        # The drain is accepted before the agent may restart. A later tick
        # must not treat a reached boundary as permission to skip a refused sink.
        boundary = self._boundary_for(node, target)
        if not self._drain(node, boundary, target):
            return False
        if not self.actions.boundary_reached(node, boundary, target):
            self.waiting = "boundary"
            return False
        self.actions.restart(node, target)
        self.digests[node] = target
        if target == self.digest_next:
            self._done.add(node)
        else:
            self._done.discard(node)
        self._completed.append({"node": node, "kind": kind, "digest": target})
        self.waiting = ""
        if node not in self._live_ids() and target not in self.package_digests():
            raise DynError(D.REFUSED_STATE, "restart left a learner outside the package set")
        if self.digests[node] not in self.package_digests():
            raise DynError(D.REFUSED_STATE, "restart digest is outside the package set")
        return True

    def _boundary_for(self, node: str, target: bytes) -> int:
        """Forward boundary is ``next_valid_from``. Abort keeps the first clock.

        The agent and the order share that pin. A later tick must not ask the
        agent for a newer clock than the drain it already issued.
        """
        if bytes(target) == self.digest_next:
            return int(self.next_valid_from)
        pinned = self._abort_boundary.get(node)
        if pinned is None:
            pinned = int(self.clock())
            self._abort_boundary[node] = pinned
        return int(pinned)

    def _seq_for(self, key: tuple, node: str) -> int:
        """One T-45 sequence per logical drain, reused until that drain is accepted."""
        found = self._issued_seq.get(key)
        if found is not None:
            return found
        seq = self._next_seq.get(node, 1)
        self._issued_seq[key] = seq
        self._next_seq[node] = seq + 1
        return seq

    def _drain(self, node: str, boundary: int, target: bytes) -> bool:
        """Record one drain. An abort reuses the first boundary for that node.

        A moving clock used to mint a new ``RolloutOrder`` on every abort
        tick. The T-45 row is one per learner per target. ``False`` means the
        sink refused; ``_sink_failure`` then carries that outcome. The same
        ``order_seq`` is submitted again so a lost reply is a replay.
        """
        target = bytes(target)
        if target == self.digest_n:
            key = (node, target)
            boundary = self._abort_boundary.get(node, int(boundary))
        else:
            key = (node, int(boundary), target)
        if key in self._drains:
            return True
        seq = self._seq_for(key, node)
        order = RolloutOrder(
            participant_id=node,
            action="drain",
            boundary_token=int(boundary),
            target_digest=target,
            reason=f"rollout {self.rollout_id} boundary {int(boundary)}",
            order_seq=seq,
        )
        outcome = self.order_sink(order)
        if not outcome.ok:
            self._sink_failure = outcome
            self.waiting = outcome.detail or outcome.status.name
            return False
        self._drains.add(key)
        self.orders.append(order)
        return True

    def _note_owners(self) -> bool:
        _learners, owners = self.fleet()
        live = {node.node_id: _digest(node.digest, node.node_id) for node in owners}
        if not self._owners:
            self._owners = dict(live)
            return False
        for node_id, digest in live.items():
            if node_id in self._owners and self._owners[node_id] != digest:
                return True
        for node_id, digest in live.items():
            self._owners.setdefault(node_id, digest)
        # [DECISION] An owner that left the fleet no longer counts toward m_min.
        for node_id in [node_id for node_id in self._owners if node_id not in live]:
            del self._owners[node_id]
        return False

    def _owner_count(self) -> int:
        self._note_owners()
        return len(self._owners)

    def _sync_joiners(self) -> None:
        """Admit live joiners. A departed id leaves the pending buckets.

        [DECISION] The same id is not re-admitted. Churn joiners are new ids.
        A digest that is not in the current publication is excluded, not adopted.
        After the publication has settled, a joiner that is not already on the
        forward digest is excluded. During abort, a joiner already on N+1 is
        queued for the reverse restart onto N.
        """
        learners, _owners = self.fleet()
        live = {node.node_id: node for node in learners}
        self._refresh_reported(live)
        for bucket in (self._pending_canary, self._pending_wave, self._wave_left, self._abort_queue):
            bucket[:] = [node for node in bucket if node in live]
        for node in learners:
            if node.node_id in self._seen or node.node_id in self._owners:
                continue
            digest = _digest(node.digest, node.node_id)
            self._seen.add(node.node_id)
            if digest not in self.package_digests():
                self.excluded.append(node.node_id)
                continue
            if digest == self.digest_next and self.phase == "aborting":
                self.digests[node.node_id] = digest
                self._done.add(node.node_id)
                self._abort_queue.append(node.node_id)
            elif digest == self.digest_next:
                self.digests[node.node_id] = digest
                self._done.add(node.node_id)
            elif self.phase in ("completed", "aborted") or self._retired:
                self.excluded.append(node.node_id)
            else:
                self.digests[node.node_id] = digest
                self._pending_wave.append(node.node_id)

    def _live_ids(self) -> set[str]:
        learners, _owners = self.fleet()
        return {node.node_id for node in learners}

    def _refresh_reported(self, live: dict | None = None) -> None:
        """Trust the fleet's current digest for learners already admitted.

        [DECISION] The cached digest is not a reason to drop N. A learner
        that reports N again is on N.
        """
        if live is None:
            learners, _owners = self.fleet()
            live = {node.node_id: node for node in learners}
        excluded = set(self.excluded)
        for node_id, node in live.items():
            if node_id in self._owners or node_id not in self._seen or node_id in excluded:
                continue
            self.digests[node_id] = _digest(node.digest, node_id)

    def _reporting(self, digest: bytes) -> list[str]:
        self._refresh_reported()
        live = self._live_ids()
        return sorted(
            node
            for node, current in self.digests.items()
            if node in live and node not in self._owners and node not in self.excluded and current == digest
        )

    def _abort_targets(self) -> list[str]:
        self._refresh_reported()
        live = self._live_ids()
        wanted = {
            node
            for node, digest in self.digests.items()
            if node in live and node not in self._owners and digest == self.digest_next
        }
        ordered: list[str] = []
        for item in reversed(self._completed):
            if item["digest"] == self.digest_next and item["node"] in wanted and item["node"] not in ordered:
                ordered.append(item["node"])
        for node in sorted(wanted):
            if node not in ordered:
                ordered.append(node)
        return ordered

    def _outside(self) -> list[str]:
        allowed = self.package_digests()
        live = self._live_ids()
        return sorted(
            node
            for node, digest in self.digests.items()
            if node in live and node not in self._owners and digest not in allowed
        )


def submit_drain_order(store, run_id, binding, guard, order: RolloutOrder, *, now_ms: int, expiry_unix_ms: int,
                       participant_term: int, incarnation: int, effective_token: int,
                       order_seq: int | None = None) -> T.Outcome:
    """Hand a learner drain to H's ``write_order``. ``upgrade`` is refused there.

    ``order_seq`` defaults to the sequence on the order. A retry of the same
    logical drain passes that sequence again.
    """
    from mesh.control.controls import write_order

    seq = order.order_seq if order_seq is None else order_seq
    return write_order(
        store,
        run_id,
        binding,
        guard,
        order.participant_id,
        incarnation,
        participant_term,
        order.action,
        order.reason,
        expiry_unix_ms,
        effective_token,
        order_seq=seq,
        now_ms=now_ms,
    )


@dataclass(frozen=True)
class RolloutLimits:
    """R-UP policy. Shorter windows require an authenticated cpu/sim profile.

    The current schema has no health_window_ms seal. Production therefore
    refuses rather than treating a local duration as signed policy.
    """
    health_window_ms: int
    m_min: int
    reserve: int

    @classmethod
    def from_run_object(cls, run, *, sim_window_ms=None):
        S.RUN_OBJECTS.validate(run)
        if run["v"] != 2:
            raise DynError(D.REFUSED_POLICY, "mounted rollout requires signed v2")
        block = run["rollout"]
        if block["canary_count"] != 1 or block["small_fleet_canary_count"] != 1 or block["wave_min"] != 1:
            raise DynError(D.REFUSED_POLICY, "R-UP requires one canary and one in flight")
        if run["execution_profile"] not in ("cpu", "sim"):
            raise DynError(D.RETRY_UNAVAILABLE, "SCHEMA-ROLLOUT: signed 120000ms window/floor CAS not mounted")
        window = 120_000 if sim_window_ms is None else _uint(sim_window_ms, "sim_window_ms")
        if window < 1 or window > 120_000 or "reserve" not in run:
            raise DynError(D.REFUSED_POLICY, "explicit bounded window and reserve required")
        return cls(window, run["m_min"], _uint(run["reserve"], "reserve"))


@dataclass(frozen=True)
class NodeHealth:
    digest: bytes
    incarnation: int
    progress: int
    healthy: bool


@dataclass(frozen=True)
class FleetSample:
    nodes: dict[str, NodeHealth]
    owners: frozenset[str]
    clock: int


class CommittedRolloutFleet:
    """Read real membership/session/ownership and the sole committed clock."""
    def __init__(self, reads, participants, *, clock_ms):
        self.reads, self.participants, self.clock_ms = reads, tuple(participants), clock_ms

    def sample(self):
        from mesh.control import members as M
        from mesh.runtime.committed_reads import CommittedReadCut, require
        from mesh.runtime.owner_assignment import OWN_ROW
        cut = self.reads.cut()
        require(type(cut) is CommittedReadCut, D.REFUSED_AUTH)
        cut._check_current()
        now = self.clock_ms()
        nodes = {}
        for pid in self.participants:
            p = cut.current_participant(pid).value
            session = cut.record("members", "sess/" + pid, M.SESSION_RECORD).value
            progress = session["rank_progress"]
            healthy = (p["status"] == "live" and session["incarnation"] == p["incarnation"]
                       and session["fresh_until"] > now and session["training_entitled"] and bool(progress))
            nodes[pid] = NodeHealth(p["package_digest"], p["incarnation"], min(progress) if progress else 0, healthy)
        owners = set()
        for block in range(cut._run["geometry"]["B"]):
            own = OWN_ROW.decode(cut.ownership(block).raw)
            pid = own["holder_pid"]
            # Missing target membership must reduce capacity, never increase it.
            if own["state"] == "ACTIVE" and pid in nodes and nodes[pid].healthy:
                p = cut.current_participant(pid).value
                if p["owner_eligibility"] and p["incarnation"] == own["holder_inc"]:
                    owners.add(pid)
        clock = cut.clock_source()["served"]
        cut._check_current()
        return FleetSample(nodes, frozenset(owners), clock)


MOUNTED_RECORD = S.Schema("rollout-state", (S.F("v", S.UINT), *S.context_fields(),
    S.F("rollout_id", S.HEX32), S.F("record_seq", S.UINT), S.F("state", S.MAP)), version=2)


def submit_upgrade_order(store, binding, supervisor_guard, rollout_guard, row, *, run_object,
                         effective_token, now_ms):
    """T45 followed by T46, retaining the original order through either retry.

    Composition owns both existing guards. T45 compares BOTH elections in
    the same services partition; a stale rollout leader cannot issue an order
    merely because the supervisor remains elected.
    """
    from mesh.control.controls import ORDER, write_order, refresh_policy
    row = ORDER.validate(row)
    if row["v"] != 2 or S.binding_of(row) != S.binding_of(binding):
        return T.Outcome(D.REFUSED_BINDING, detail="upgrade delivery binding differs")
    outcome = write_order(store, binding["run_id"], binding, supervisor_guard,
        row["participant_id"], row["incarnation"], row["participant_term"], row["action"], row["reason"],
        row["expiry_unix_ms"], effective_token, now_ms=now_ms, order_seq=row["order_seq"],
        order_id=row["order_id"], upgrade=row["upgrade"], run_object=run_object, rollout_guard=rollout_guard)
    if not outcome.ok:
        return outcome
    return refresh_policy(store, binding["run_id"], supervisor_guard, binding, supported_versions=(2,))


class MountedRolloutController:
    """Serial learner then owner orders under the existing leased election.

    Every intent is committed before delivery. UNKNOWN leaves the same bytes,
    sequence, target and deadline pending. The agent owns exact drain and native
    replacement; this controller waits for authenticated rejoin/progress.
    Current unsealed bounds are cpu/sim only, never production authority.
    """
    def __init__(self, *, election, leadership, run_object, rollout_id, digest_n, digest_next,
                 learners, owners, order_factory, order_sink, fleet, clock_ms,
                 cancel_agent, sim_window_ms=None):
        from mesh.control.lease import Election, Leadership
        from mesh.wire import ids
        if type(election) is not Election or type(leadership) is not Leadership:
            raise DynError(D.REFUSED_AUTH, "existing elected rollout service required")
        if (election.service != "rollout" or election.p.domain != "services"
                or election.svc_suffix != leader_key(run_object["run_id"])):
            raise DynError(D.REFUSED_ROLE, "wrong rollout election")
        if not S.ids.is_hex32(rollout_id):
            raise DynError(D.RECORD_REJECTED, "rollout_id")
        self.limits = RolloutLimits.from_run_object(run_object, sim_window_ms=sim_window_ms)
        self.ro, self.election, self.lead = run_object, election, leadership
        self.binding = dict(v=1, **S.binding_of(run_object))
        if S.binding_of(election.binding) != S.binding_of(self.binding):
            raise DynError(D.REFUSED_BINDING, "election/run differs")
        self.rollout_id, self.n, self.next = rollout_id, _digest(digest_n, "N"), _digest(digest_next, "N+1")
        if self.n == self.next:
            raise DynError(D.REFUSED_DIGEST, "N/N+1 must differ")
        self.factory, self.sink, self.fleet, self.clock_ms = order_factory, order_sink, fleet, clock_ms
        self.cancel_agent = cancel_agent
        self._pending = None
        participants = list(learners) + list(owners)
        if (len(set(participants)) != len(participants) or any(not ids.is_hex64(p) for p in participants)):
            raise DynError(D.RECORD_REJECTED, "exact distinct participant ids required")
        self.spec = dict(run_digest=ids.sha256(S.RUN_OBJECTS.encode(run_object)), digest_n=self.n,
                         digest_next=self.next, learners=list(learners), owners=list(owners),
                         health_window_ms=self.limits.health_window_ms)
        self.suffix = record_suffix(rollout_id)
        row, _ = election.store.get(election.p.key(self.suffix))
        self.raw = b"" if row is None else row.value
        if row is not None:
            record = MOUNTED_RECORD.decode(row.value)
            if S.binding_of(record) != S.binding_of(self.binding) or record["rollout_id"] != rollout_id:
                raise DynError(D.REFUSED_BINDING, "durable rollout binding differs")
            self.seq, self.state = record["record_seq"], record["state"]
            if self.state["spec"] != self.spec:
                raise DynError(D.PAYLOAD_FORK, "durable rollout plan differs")
        else:
            self.seq = 0
            self.state = dict(spec=self.spec, phase="learners", queue=list(learners), done=[],
                              active=b"", rollback=False, observed_ms=0, baseline=0, clock_floor=0,
                              time_floor=0, owner_requested=False)

    def _live(self):
        from mesh.control.client import StoreError
        if self.lead.lost:
            raise DynError(D.RETRY_NOT_LEADER, "rollout lease lost")
        try:
            row, _ = self.election.store.get(self.election.p.key(self.election.svc_suffix))
        except StoreError as exc:
            raise DynError(D.RETRY_UNAVAILABLE, str(exc)) from None
        g = self.lead.guard
        if row is None or (row.value, row.mod_revision, row.lease) != (g.value, g.leader_revision, g.lease_id):
            raise DynError(D.RETRY_NOT_LEADER, "rollout election changed")

    def _save(self, state):
        self._live()
        if self._pending is None:
            seq = self.seq + 1
            raw = MOUNTED_RECORD.encode(dict(v=2, **S.binding_of(self.binding), rollout_id=self.rollout_id,
                                             record_seq=seq, state=state))
            self._pending = seq, state, raw
        seq, state, raw = self._pending
        q = T.q_key("rollout", self.rollout_id, seq)
        phash = T.payload_hash(dict(record=raw))
        def build(reads):
            current = reads.get(self.suffix)
            if (b"" if current is None else current.value) != self.raw:
                raise T.Refuse(D.REFUSED_PREDECESSOR, "rollout predecessor changed")
            if reads.get("policy") is None:
                raise T.Refuse(D.REFUSED_POLICY, "rollout policy unavailable")
            policy = S.POLICY_COPIES.decode(reads.get("policy").value)
            if policy["run_object_digest"] != self.spec["run_digest"]:
                raise T.Refuse(D.REFUSED_BINDING, "rollout policy/run changed")
            tx = T.Txn(self.election.p)
            tx.lineage(self.binding).policy(reads.get("policy"), supported_versions=(2,))
            tx.leader(self.lead.guard, service="rollout").row(self.suffix, current)
            tx.put(self.suffix, raw).receipt(q, phash, "OK", self.binding)
            return tx
        outcome = T.commit(self.election.store, self.election.p, q=q, phash=phash,
            read_suffixes=["lineage", "policy", self.election.svc_suffix, self.suffix], build=build)
        if outcome.ok:
            self.seq, self.raw, self.state = seq, raw, state
            self._pending = None
        elif outcome.status != D.UNKNOWN_COMMIT:
            self._pending = None
        return outcome

    def request_owner_wave(self):
        if self.state["phase"] != "owners_wait":
            return T.Outcome(D.REFUSED_STATE, detail="learner arm has not completed")
        return self._save(dict(self.state, phase="owners", queue=list(self.spec["owners"]), owner_requested=True))

    def upgrade_order(self, *, participant_id, target_digest, boundary_token):
        from mesh.control.controls import ORDER
        row = ORDER.validate(self.factory(participant_id, target_digest, boundary_token))
        if (row["v"] != 2 or S.binding_of(row) != S.binding_of(self.binding)
                or row["participant_id"] != participant_id or row["upgrade"]["target_digest"] != target_digest
                or row["upgrade"]["boundary_token"] != boundary_token):
            raise DynError(D.REFUSED_BINDING, "order factory changed rollout identity")
        return ORDER.encode(row)

    def abort(self):
        """Cancel the active agent before scheduling authenticated reverse orders."""
        if self.state["phase"] in ("aborting", "aborted"):
            return T.Outcome(D.OK, detail=self.state["phase"])
        # Cancel intent is durable before crossing the native IPC boundary.
        return self._save(dict(self.state, phase="cancel_pending", rollback=True))

    def step(self):
        import copy
        from mesh.control.controls import ORDER
        self._live()
        if self._pending is not None:
            return self._save(self._pending[1])
        state = copy.deepcopy(self.state)
        sample, now = self.fleet.sample(), self.clock_ms()
        if sample.clock < state["clock_floor"] or now < state["time_floor"]:
            return T.Outcome(D.HEAD_STALE, detail="rollout clock regressed")
        qualifying = False
        if state["active"] and state["phase"] != "cancel_pending":
            active = ORDER.decode(state["active"])
            node = sample.nodes.get(active["participant_id"])
            qualifying = (node is not None and node.healthy
                          and node.digest == active["upgrade"]["target_digest"]
                          and node.incarnation > active["incarnation"]
                          and node.progress > state["baseline"])
            if not state["rollback"] and (now >= active["expiry_unix_ms"] or
                    (state["observed_ms"] and not qualifying)):
                # Cancellation cannot spend capacity. Persist a known failed
                # canary/expired intent even while the capacity floor pauses
                # all further replacement/rollback work.
                return self.abort()
            if state["rollback"] and state["observed_ms"] and not qualifying:
                # Rollback cannot abort itself. Forget the elapsed health even
                # if capacity or delivery would otherwise pause this step.
                state.update(observed_ms=0, clock_floor=sample.clock, time_floor=now)
                return self._save(state)
        if state["phase"] != "cancel_pending" and len(sample.owners) < self.limits.m_min + self.limits.reserve:
            return T.Outcome(D.REFUSED_LIMIT, detail="m_min + reserve capacity floor")
        state.update(clock_floor=sample.clock, time_floor=now)
        phase = state["phase"]
        if phase == "cancel_pending":
            if state["active"]:
                self._live()
                out = self.cancel_agent(ORDER.decode(state["active"]))
                if not out.ok:
                    return out
            # Include the in-flight target: a lost launch reply may already run
            # N+1 even if no completion was recorded by this controller.
            candidates = list(reversed(state["done"]))
            if state["active"]:
                pid = ORDER.decode(state["active"])["participant_id"]
                if pid not in candidates:
                    candidates.insert(0, pid)
            state.update(phase="aborting", queue=candidates, active=b"", observed_ms=0)
            return self._save(state)
        if phase in ("aborted", "completed", "owners_wait"):
            return T.Outcome(D.OK, detail=phase)
        if not state["active"]:
            if not state["queue"]:
                state["phase"] = "aborted" if state["rollback"] else ("owners_wait" if phase == "learners" else "completed")
                return self._save(state)
            pid = state["queue"][0]
            if pid not in sample.nodes or not sample.nodes[pid].healthy:
                return T.Outcome(D.RETRY_UNAVAILABLE, detail="target unavailable")
            if pid in sample.owners and len(sample.owners - {pid}) < self.limits.m_min + self.limits.reserve:
                return T.Outcome(D.REFUSED_LIMIT, detail="owner removal would breach floor")
            target = self.n if state["rollback"] else self.next
            state["active"] = self.upgrade_order(participant_id=pid, target_digest=target, boundary_token=sample.clock)
            state.update(observed_ms=0, baseline=sample.nodes[pid].progress)
            return self._save(state)
        order = ORDER.decode(state["active"])
        pid = order["participant_id"]
        if now >= order["expiry_unix_ms"]:
            return self.abort() if not state["rollback"] else T.Outcome(D.REFUSED_DEADLINE, detail="rollback original deadline")
        self._live()
        outcome = self.sink(order)
        if not outcome.ok:
            return outcome
        node = sample.nodes.get(pid)
        if node is None or not node.healthy:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail="replacement unavailable")
        if not qualifying:
            if (node.digest == order['upgrade']['target_digest']
                    and node.incarnation > order['incarnation'] and node.progress == state['baseline']):
                return T.Outcome(D.OK, detail="quiescent rejoin; awaiting productive advance under original expiry")
            return T.Outcome(D.OK, detail="replacement rejoin/progress")
        if not state["observed_ms"]:
            state["observed_ms"] = max(1, now)
            return self._save(state)
        if now - state["observed_ms"] < self.limits.health_window_ms:
            return T.Outcome(D.OK, detail="canary health window")
        if pid not in state["done"]:
            state["done"].append(pid)
        state["queue"].pop(0)
        state.update(active=b"", observed_ms=0)
        return self._save(state)
