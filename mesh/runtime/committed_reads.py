"""Read existing records from one accepted, CID-checked head closure.

This module allocates no wire records. HeadAcceptor and HeadKeeper remain the
authority; a cached blob, snapshot, or locally constructed Accepted is not one.
Missing source mounts refuse; immutable cache entries never supply authority.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from types import MappingProxyType
import threading
import time

from mesh.control import heads as H, schema as S
from mesh.data.tiles import CorpusManifest, CorpusMemberTable
from mesh.discovery import records as R
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.RECORD_REJECTED, detail=""):
    if not ok:
        raise DynError(status, detail)


@dataclass(frozen=True)
class ReadBudget:
    deadline: float
    cancel: object = None

    def check(self):
        require(self.cancel is None or not self.cancel.is_set(), D.RETRY_UNAVAILABLE, "read cancelled")
        require(time.monotonic() < self.deadline, D.REFUSED_DEADLINE, "read deadline")

    @contextmanager
    def locked(self, lock):
        """Acquire the original adoption lock within this read's budget."""
        self.check()
        acquire = getattr(lock, 'acquire', None)
        if acquire is None:
            with lock:
                self.check()
                yield
            return
        acquire_budget = getattr(lock, 'acquire_budget', None)
        if acquire_budget is not None:
            acquire_budget(self)
        else:
            while True:
                self.check()
                if acquire(timeout=max(0,min(.01,self.deadline-time.monotonic()))):
                    break
        try:
            self.check()
            yield
        finally:
            lock.release()


class CidCache:
    """Bounded immutable bytes only. Cache hits never bypass head/floor checks."""

    def __init__(self, max_bytes=16 << 20):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("positive cache budget required")
        self.max_bytes, self._size = max_bytes, 0
        self._items = OrderedDict()
        self._lock = threading.Lock()
        self._closure_cache = OrderedDict()
        self._closure_lock = threading.Lock()
        # Off: two threads that miss the same CID both fetch it (the behaviour of every release so
        # far).  On (a learner's own choice, mesh/participant/local_options.py): the second thread
        # waits, inside its own budget, for the first one's verified bytes.
        self.single_flight = False
        self._inflight = {}
        self.single_flight_waits = 0

    def get_verified_closure(self, key):
        with self._closure_lock:
            val = self._closure_cache.get(key)
            if val is not None:
                self._closure_cache.move_to_end(key)
            return val

    def put_verified_closure(self, key, value):
        with self._closure_lock:
            self._closure_cache[key] = value
            self._closure_cache.move_to_end(key)
            while len(self._closure_cache) > 8:
                self._closure_cache.popitem(last=False)

    def resident_cids(self, cids, *, budget):
        """A read-order hint only. A later get still checks the requested CID and budget."""
        with budget.locked(self._lock):
            return [cid for cid in cids if cid in self._items]

    def get(self, cid, fetch, budget, *, limit=H.MAX_SNAPSHOT_BYTES):
        budget.check()
        require(ids.is_cid(cid), D.REFUSED_DIGEST, "invalid CID")
        mine = None
        while True:
            with budget.locked(self._lock):
                raw = self._items.get(cid)
                if raw is not None:
                    require(len(raw) <= limit, D.REFUSED_LIMIT, "read object too large")
                    self._items.move_to_end(cid)
                    return raw
                if not self.single_flight:
                    break
                other = self._inflight.get(cid)
                if other is None:
                    mine = self._inflight[cid] = threading.Event()
                    break
                self.single_flight_waits += 1
            # Another thread is fetching this CID.  Wait for it within this caller's own deadline
            # and cancellation; then look again.  If it failed, or its bytes were too large to
            # keep, this caller fetches for itself: nothing is taken on another caller's word
            # beyond what a cache hit already is (bytes whose CID was checked on arrival).
            while not other.wait(0.01):
                budget.check()
            budget.check()
        try:
            raw = fetch(cid)
            budget.check()
            require(raw is not None, D.RETRY_UNAVAILABLE, "closure bytes unavailable")
            require(type(raw) is bytes and ids.cid(raw) == cid, D.REFUSED_DIGEST, "closure CID mismatch")
            require(len(raw) <= limit, D.REFUSED_LIMIT, "read object too large")
            with budget.locked(self._lock):
                if cid not in self._items and len(raw) <= self.max_bytes:
                    while self._items and self._size + len(raw) > self.max_bytes:
                        _, old = self._items.popitem(last=False)
                        self._size -= len(old)
                    self._items[cid] = raw
                    self._size += len(raw)
        finally:
            if mine is not None:
                with self._lock:
                    if self._inflight.get(cid) is mine:
                        del self._inflight[cid]
                mine.set()
        budget.check()
        return raw


@dataclass(frozen=True)
class SourceProof:
    head_cid: bytes
    domain: str
    partition: str
    lineage_id: str
    revision: int
    digest: bytes
    bundle_cid: bytes = b""
    source_vector_cid: bytes = b""
    dependency_vector_cid: bytes = b""
    mode: str = "row"


@dataclass(frozen=True)
class RecordRead:
    """Local result; exact canonical record bytes and their committed source."""

    raw: bytes
    proof: SourceProof

    @property
    def value(self):
        return cbor.decode(self.raw)

    @property
    def cid(self):
        return ids.cid(self.raw)


@dataclass(frozen=True)
class TerminalWork:
    grant_raw: bytes
    records: tuple[RecordRead, ...]
    completed_input_tokens: int
    head_cid: bytes


def read_binding(binding):
    """Normalize the two supported binding representations at the boundary."""
    fields = ("run_genesis_id", "run_id", "lineage_id")
    return {k: binding[k] if isinstance(binding, dict) else getattr(binding, k) for k in fields}


class CommittedReadCut:
    """Pinned accepted cut, obtained through a live keeper, never a snapshot alone.

    ``fetch`` reads immutable closure bytes. Network implementations must honor
    the supplied ReadBudget; participant adapters use local ClosureStore.get.
    Schema owns source-cover validation, including explicit empty partitions.
    """

    def __init__(self, keeper, *, binding, participant_id, incarnation, budget,
                 cache=None, fetch=None, expected_head=None):
        with cbor.decoding_scope():
            self._initialize(keeper,binding=binding,participant_id=participant_id,
                incarnation=incarnation,budget=budget,cache=cache,fetch=fetch,expected_head=expected_head)

    def _initialize(self, keeper, *, binding, participant_id, incarnation, budget,
                    cache=None, fetch=None, expected_head=None):
        self.keeper, self.budget = keeper, budget
        self.cache = cache if cache is not None else CidCache()
        self._fetch = fetch if fetch is not None else keeper.store.get
        self.binding = read_binding(binding)
        self.participant_id, self.incarnation = participant_id, incarnation
        require(type(participant_id) is str and ids.is_hex64(participant_id)
                and type(incarnation) is int and incarnation > 0, D.WRONG_INCARNATION)
        budget.check()
        # Real HeadKeeper serializes current/adopt/floor changes with this RLock.
        # Lightweight local fixtures without a keeper lock are single threaded.
        self._lock = getattr(keeper, "_lock", nullcontext())
        with budget.locked(self._lock):
            accepted = keeper.current()
        require(type(accepted) is H.Accepted, D.HEAD_STALE, "no usable accepted head")
        self.head_cid = accepted.head_cid
        if expected_head is not None:
            require(expected_head == self.head_cid, D.HEAD_BELOW_FLOOR, "signed request head changed")
        self._check_current()
        require(ids.cid(accepted.head_env) == self.head_cid, D.REFUSED_DIGEST, "accepted head CID changed")
        root_pubkey = getattr(keeper.acceptor, "root_pubkey", None)
        expected_genesis_bytes = None
        if (
            isinstance(accepted.run_object, dict)
            and 'bootstrap_contributors_cid' in accepted.run_object
            and hasattr(getattr(keeper, 'acceptor', None), 'trust')
            and hasattr(keeper.acceptor.trust, 'genesis')
        ):
            expected_genesis_bytes = cbor.encode(
                keeper.acceptor.trust.genesis(self.binding['run_genesis_id'])
            )
        fetch_identity = getattr(self._fetch, "_cache_identity", None)
        if fetch_identity is None:
            fetch_self = getattr(self._fetch, "__self__", None)
            fetch_func = getattr(self._fetch, "__func__", None)
            if fetch_self is not None and fetch_func is not None:
                fetch_identity = (id(fetch_self), fetch_func)
            else:
                fetch_identity = id(self._fetch)
        closure_key = (
            self.head_cid,
            accepted.head_env,
            id(keeper.trust),
            fetch_identity,
            root_pubkey,
            expected_genesis_bytes,
            self.binding["run_genesis_id"],
            self.binding["run_id"],
            self.binding["lineage_id"],
        )
        cached_closure = self.cache.get_verified_closure(closure_key)
        if cached_closure is not None:
            (
                self._head,
                self._run,
                cached_relay_set,
                cached_voter_list,
                cached_policy,
                self._bundle,
                self._sources,
                self._dependencies,
                self._rows,
                self._limit,
            ) = cached_closure
            envelope.verify(
                "control-head",
                accepted.head_env,
                lambda kid: keeper.trust.control_service_key(self.binding["lineage_id"], kid),
            )
            require(self._head == accepted.head, D.REFUSED_DIGEST, "accepted head bytes changed")
            require(S.binding_of(self._head) == self.binding, D.WRONG_RUN)
            require(
                self._run == accepted.run_object
                and cached_relay_set == accepted.relay_set
                and cached_voter_list == accepted.voter_list,
                D.REFUSED_DIGEST,
                "accepted document changed",
            )
            require(cached_policy == accepted.policy, D.REFUSED_BINDING, "policy differs from accepted closure")
            from mesh.control import learner_tier as _LT, open_admission as OA
            is_tier1_owner = any(
                o.get("participant_id") == participant_id
                for o in (self._run.get("native_initialization") or {}).get("owners", ())
            )
            skip_pterm = OA.light_heads_enabled(self._run) or (
                _LT.is_enabled(self._run) and not is_tier1_owner
            )
            if not skip_pterm:
                term = self.record("members", "pterm/" + participant_id, R.PTERM).value
                require((term["participant_id"], term["incarnation"]) == (participant_id, incarnation),
                        D.WRONG_INCARNATION)
                require(term["status"] == "live", D.REFUSED_AUTH, "participant revoked")
            self._participant_fences()
            self._check_current()
            return
        self._head = S.CONTROL_HEAD.decode(envelope.verify("control-head", accepted.head_env,
            lambda kid: keeper.trust.control_service_key(self.binding["lineage_id"], kid)).body_bytes)
        require(self._head == accepted.head, D.REFUSED_DIGEST, "accepted head bytes changed")
        require(S.binding_of(self._head) == self.binding, D.WRONG_RUN)
        def stage(cid):
            # This constructor has not exposed a cut or authorized a read.
            # Load only CID-checked immutable bytes under the SAME original
            # budget. All signatures/schemas/source-cover checks below remain.
            # The original record/fence/closing floor checks MUST succeed
            # before construction returns, so any intervening adoption,
            # disqualification, stale head or cancellation still refuses.
            return self.cache.get(cid,self._fetch,self.budget,
                limit=getattr(self,"_limit",H.MAX_SNAPSHOT_BYTES))

        # Check immutable document bytes against the accepted objects, rather
        # than allowing a mutable Accepted dictionary to supply new values.
        documents = (("run_object_cid", "run_object", S.RUN_OBJECTS, "run-object"),
                     ("relay_set_cid", "relay_set", S.RELAY_SET, "relay-set"),
                     ("voter_list_cid", "voter_list", S.VOTER_LIST, "voter-list"))
        decoded = {}
        for field, attr, schema, record in documents:
            obj = schema.decode(envelope.verify(record, stage(self._head[field]),
                lambda kid: keeper.trust.control_service_key(self.binding["lineage_id"], kid)).body_bytes)
            decoded[attr] = obj
            require(obj == getattr(accepted, attr), D.REFUSED_DIGEST, "accepted document changed")
            if attr == "run_object":
                self._limit = H.V2_SNAPSHOT_BYTES if obj["v"] == 2 else H.MAX_SNAPSHOT_BYTES
                # The version is itself signed. Recheck its initial fetch under
                # that cap, then apply the cap to every remaining document.
                stage(self._head[field])
        self._run = decoded["run_object"]
        policy = S.POLICY_COPIES.decode(stage(self._head["policy_cid"]))
        require(policy == accepted.policy and policy["run_object_cid"] == self._head["run_object_cid"],
                D.REFUSED_BINDING, "policy differs from accepted closure")
        bundle = S.HEAD_BUNDLE.decode(stage(self._head["head_bundle_cid"]))
        self._bundle = bundle
        require(bundle["seq"] == self._head["seq"]
                and bundle["coherent_policy_generation"] == policy["policy_seq"]
                and all(bundle["snapshot_commitments"][f] == self._head[f] for f in S.SNAPSHOT_FIELDS),
                D.REFUSED_BINDING, "head bundle differs")
        self._sources = cbor.decode(stage(bundle["source_vector_cid"]))
        self._dependencies = cbor.decode(stage(bundle["dependency_vector_cid"]))
        S.source_vector_bytes(self._sources)
        S.dependency_vector_bytes(self._dependencies)
        if self._run["v"] == 2:
            S.validate_policy_binding(policy, self._run, stage(self._head["run_object_cid"]))
            H.validate_v2_policy_closure(self._run, policy, stage,
                expected_etcd_cluster_id=decoded["voter_list"]["etcd_cluster_id"],
                root_pubkey=getattr(keeper.acceptor, "root_pubkey", None),
                **(dict(expected_cluster_genesis=keeper.acceptor.trust.genesis(self.binding['run_genesis_id']))
                    if 'bootstrap_contributors_cid' in self._run else {}))
            require(set(S.run_policy_dependencies(self._run)) <=
                    {(e["cid"], e["record"]) for e in self._dependencies},
                    D.REFUSED_RECEIPT, "head omits policy dependencies")
        combined_raw = stage(bundle["snapshot_cid"])
        combined = cbor.decode(combined_raw)
        self._rows = {(e["domain"], e["partition"], e["k"]): e["row"] for e in combined}
        require(len(self._rows) == len(combined), D.REFUSED_DUPLICATE, "ambiguous source rows")
        # Both v2 cover validators check the complete canonical array and its
        # byte limit. The v1 singleton validator only checks its partitions.
        if self._run["v"] == 1:
            S.snapshot_bytes(combined)
        require(len(combined) == bundle["snapshot_count"], D.REFUSED_DIGEST, "partial snapshot")
        snapshot_bytes = {field: stage(self._head[field]) for field in H.SNAPSHOT_SOURCES}
        if self._run['v'] == 2 and 'cluster_geneses_cid' not in self._run:
            H.validate_singleton_snapshot_bytes(self._run, self._sources, snapshot_bytes, combined_raw)
        else:
            H.validate_v2_snapshot_cover(self._run, self._sources,
                {field: cbor.decode(raw) for field, raw in snapshot_bytes.items()}, combined,
                fetch=stage, run_object_env=stage(self._head["run_object_cid"]))
        if "cluster_geneses_cid" in self._run:
            require(all(self._rows.get((s["domain"], s["partition"], "policy")) ==
                S.POLICY_COPIES.encode(policy) for s in self._sources), D.REFUSED_POLICY,
                "source partition policy differs from accepted cut")
        H.validate_source_dependencies(combined, self._dependencies, stage,
                                       policy_cid=self._head["policy_cid"], run_object=self._run)
        self._rows = MappingProxyType(self._rows)
        self.cache.put_verified_closure(
            closure_key,
            (
                self._head,
                self._run,
                decoded["relay_set"],
                decoded["voter_list"],
                policy,
                self._bundle,
                self._sources,
                self._dependencies,
                self._rows,
                getattr(self, "_limit", H.MAX_SNAPSHOT_BYTES),
            ),
        )
        from mesh.control import learner_tier as _LT, open_admission as OA
        is_tier1_owner = any(
            o.get("participant_id") == participant_id
            for o in (self._run.get("native_initialization") or {}).get("owners", ())
        )
        skip_pterm = OA.light_heads_enabled(self._run) or (
            _LT.is_enabled(self._run) and not is_tier1_owner
        )
        if not skip_pterm:
            term = self.record("members", "pterm/" + participant_id, R.PTERM).value
            require((term["participant_id"], term["incarnation"]) == (participant_id, incarnation),
                    D.WRONG_INCARNATION)
            require(term["status"] == "live", D.REFUSED_AUTH, "participant revoked")
        self._participant_fences()
        self._check_current()

    def _check_current(self):
        self.budget.check()
        with self.budget.locked(self._lock):
            accepted = self.keeper.current()
            require(type(accepted) is H.Accepted, D.HEAD_STALE, "no usable accepted head")
            require(accepted.head_cid == self.head_cid, D.HEAD_BELOW_FLOOR, "accepted cut changed")
            acceptor = self.keeper.acceptor
            require(acceptor.adopted is accepted and acceptor.floor is not None
                    and acceptor.floor.head_cid == self.head_cid and self.head_cid not in acceptor.disqualified,
                    D.HEAD_BELOW_FLOOR, "cut is not the accepted floor")
            return accepted

    def _participant_fences(self):
        # Each authenticated partition covers its own fence key, including
        # explicitly empty partitions. A fence in any required home refuses.
        key = f"fence/{self.participant_id}/{self.incarnation}"
        for source in self._sources:
            require((source["domain"], source["partition"], key) not in self._rows,
                    D.REFUSED_AUTH, "participant fenced in source domain")

    def blob(self, cid):
        self._check_current()
        raw = self.cache.get(cid, self._fetch, self.budget, limit=getattr(self, "_limit", H.MAX_SNAPSHOT_BYTES))
        self._check_current()
        return raw

    def _source(self, domain, partition):
        sources = [e for e in self._sources if (e["domain"], e["partition"], e["lineage_id"])
                   == (domain, partition, self.binding["lineage_id"])]
        require(len(sources) == 1 and sources[0]["revision"] > 0, D.REFUSED_RECEIPT,
                "missing authenticated source")
        return sources[0]

    def _proof(self, domain, partition, mode="row"):
        s = self._source(domain, partition)
        return SourceProof(self.head_cid, domain, partition, s["lineage_id"], s["revision"], s["digest"],
            self._head["head_bundle_cid"], self._bundle["source_vector_cid"],
            self._bundle["dependency_vector_cid"], mode)

    def record(self, domain, key, schema, *, partition="0"):
        self._check_current()
        proof = self._proof(domain, partition)
        raw = self._rows.get((domain, partition, key))
        require(raw is not None, D.REFUSED_STATE, "record absent from complete accepted source")
        schema.decode(raw)
        self._check_current()
        return RecordRead(raw, proof)

    def _ownership_routes(self):
        from mesh.control.genesis import verify_route_spec
        routes = cbor.decode(self.blob(self._run["route_map_cid"]))
        verify_route_spec(self._run, routes)
        return routes

    def _home(self, block):
        self._block(block)
        if self._run["v"] == 1:
            return "0"
        return self._route_home(self._ownership_routes(), block)

    def _route_home(self, routes, block):
        home = S.ownership_home(self._run, routes, block)
        require(home is not None, D.REFUSED_BINDING, "block lacks authenticated home")
        return home

    def _ownership_at(self, block, home):
        result = self.record("ownership", f"own/{block}", R.OWN, partition=home)
        require(result.value["block"] == block, D.REFUSED_BINDING)
        return result

    def ownership(self, block):
        return self._ownership_at(block, self._home(block))

    def ownership_homes(self, blocks):
        """Resolve each requested block against the same authenticated route cover."""
        routes = None if self._run["v"] == 1 else self._ownership_routes()
        for block in blocks:
            self.budget.check()
            self._block(block)
            yield block, "0" if routes is None else self._route_home(routes, block)

    def ownership_rows(self, blocks):
        """Read a roster in one accepted cut, validating its full route cover once."""
        for block, home in self.ownership_homes(blocks):
            yield block, self._ownership_at(block, home)

    def ownership_optional(self, block):
        """Absence is meaningful only in the complete accepted home source."""
        home = self._home(block)
        self._check_current()
        self._source('ownership', home)
        if ('ownership', home, f'own/{block}') not in self._rows:
            self._check_current()
            return None
        return self.ownership(block)

    def attempt(self, block):
        self._block(block)
        result = self.record("ownership", f"xfer/{block}", R.XFER, partition=self._home(block))
        row = result.value
        require(row["block"] == block and (self.participant_id, self.incarnation) in
                ((row["from_pid"], row["from_inc"]), (row["to_pid"], row["to_inc"])), D.REFUSED_BINDING)
        return result

    def head(self, block):
        return self._head_at(block, self._home(block))

    def _head_at(self, block, home):
        from mesh.runtime.backbone.dyn_handlers.publication import HEAD
        require("verification_policy" not in self._run or self._run.get("native_initialization", {}).get("v") == 3, D.REFUSED_RECEIPT,
                "enabled candidate proof validation requires schema/owner mount")
        result = self.record("ownership", f"head/{block}", HEAD, partition=home)
        require(result.value["block"] == block, D.REFUSED_BINDING)
        if "verification_policy" in self._run:
            from mesh.runtime.native_first_history import accepted
            accepted(self, block, result)
        return result

    def head_optional(self, block):
        return self._head_optional_at(block, self._home(block))

    def _head_optional_at(self, block, home):
        self._check_current()
        self._source("ownership", home)
        if ("ownership", home, f"head/{block}") not in self._rows:
            self._check_current()
            return None
        return self._head_at(block, home)

    def head_inventory(self, blocks):
        """Return a verified head or proven absence for every requested owner block."""
        for block, home in self.ownership_homes(blocks):
            yield block, self._head_optional_at(block, home)

    def current_participant(self, pid):
        from mesh.control.members import PARTICIPANT_RECORD
        require(ids.is_hex64(pid), D.RECORD_REJECTED)
        result = self.record("members", "part/" + pid, PARTICIPANT_RECORD)
        require(result.value["participant_id"] == pid, D.REFUSED_BINDING)
        return result

    def session(self, pid, inc):
        from mesh.control.members import SESSION_RECORD
        require(ids.is_hex64(pid) and type(inc) is int and inc > 0, D.WRONG_INCARNATION)
        result = self.record("members", "sess/" + pid, SESSION_RECORD)
        require((result.value["participant_id"], result.value["incarnation"]) == (pid, inc), D.WRONG_INCARNATION)
        return result

    def policy(self):
        raw = self.blob(self._head["policy_cid"])
        S.POLICY_COPIES.decode(raw)
        return RecordRead(raw, self._proof("services", "0", "dependency"))

    def owner_evidence(self, pid, inc):
        require(ids.is_hex64(pid) and type(inc) is int and inc > 0, D.WRONG_INCARNATION)
        result = self.record("members", "owner-evidence/" + pid, S.OWNER_CAPABILITY_SOURCE)
        value = result.value
        require((value["participant_id"], value["incarnation"]) == (pid, inc), D.WRONG_INCARNATION)
        require(S.binding_of(value) == self.binding and value["run_object_cid"] == self._head["run_object_cid"]
                and value["capability_limits_cid"] == self._run.get("capability_limits"), D.REFUSED_BINDING)
        if value["policy_cid"] != self._head["policy_cid"]:
            prior_policy = S.POLICY_COPIES.decode(self.blob(value["policy_cid"]))
            current_policy = S.POLICY_COPIES.decode(self.blob(self._head["policy_cid"]))
            require(
                S.binding_of(prior_policy) == self.binding
                and prior_policy["run_object_cid"] == self._head["run_object_cid"]
                and prior_policy["capability_limits"] == self._run.get("capability_limits")
                and prior_policy["policy_seq"] <= current_policy["policy_seq"],
                D.REFUSED_BINDING,
            )
        self.blob(value["evidence_cid"])
        return result

    def serving(self, kind, object_id, caller_epoch):
        from mesh.control.services.placement import decode_object, object_suffix
        require(type(kind) is str and kind in ("trunk-home", "tile", "mailbox")
                and type(object_id) is str and bool(object_id)
                and type(caller_epoch) is int and caller_epoch >= 0, D.RECORD_REJECTED)
        if kind == "trunk-home":
            require(object_id.isascii() and object_id.isdecimal() and str(int(object_id)) == object_id,
                    D.RECORD_REJECTED)
        key = object_suffix(kind, object_id)
        schema = {"trunk-home": R.HOME, "tile": R.TILE, "mailbox": R.MBOX}[kind]
        result = self.record("placement", key, schema)
        row = decode_object(kind, result.raw)
        object_value = row[{"trunk-home": "frag", "tile": "cid", "mailbox": "owner_pid"}[kind]]
        expected_id = object_value.hex() if kind == "tile" else str(object_value)
        require(expected_id == object_id, D.REFUSED_BINDING, "placement row object differs")
        require(row["epoch"] == caller_epoch, D.REFUSED_EPOCH)
        # Return the exact placement row, including loss/degraded/single-copy
        # flags; reading it does not authorize a serving or transfer effect.
        return result

    def completion(self, range_id, part):
        from mesh.data.grants import COMPLETION
        from mesh.control import txn as T
        require(ids.is_hex32(range_id) and type(part) is int and part >= 0, D.RECORD_REJECTED)
        result = self.record("grants", S.rest("completion-index", range_id, part), COMPLETION)
        row = result.value
        body = dict(range_id=range_id, part=part, tokens=row["tokens"])
        require(S.binding_of(row) == self.binding and row["range_id"] == range_id and row["part"] == part
                and row["result"] == "OK" and row["tokens"] > 0
                and row["payload_hash"] == T.payload_hash(body), D.REFUSED_RECEIPT)
        self._check_current()
        return result

    def _block(self, block):
        require(type(block) is int and 0 <= block < self._run["geometry"]["B"], D.RECORD_REJECTED)

    def lookup_range(self, range_id):
        from mesh.data.grants import RANGE
        require(type(range_id) is str and len(range_id) == 32
                and all(c in "0123456789abcdef" for c in range_id), D.RECORD_REJECTED)
        row = self.record("grants", "range/" + range_id, RANGE).value
        require(row["range_id"] == range_id and (row["participant_id"], row["incarnation"])
                == (self.participant_id, self.incarnation), D.REFUSED_BINDING)
        return row

    def issued_range(self, grant_id):
        """Exact original issue bytes from the retained request window/archive.

        A mutable live range is insufficient evidence of the original grant.
        Missing request-index exports remain an upstream mount requirement.
        """
        grant, _, _ = self._issued_record(grant_id)
        return grant

    def _retained_issue(self, grant_id):
        from mesh.control import txn as T
        from mesh.data.grants import RANGE
        matches = [(p, raw) for (d, p, k), raw in self._rows.items()
                   if d == "grants" and k == "issue/" + grant_id]
        require(len(matches) == 1, D.REFUSED_RECEIPT, "missing or ambiguous retained issue")
        home, raw = matches[0]
        value = S.ISSUED_RANGE_SOURCE.decode(raw)
        grant = RANGE.decode(value["grant_bytes"])
        pid, inc, seq = self.participant_id, self.incarnation, value["request_sequence"]
        payload = dict(participant_id=pid, incarnation=inc, request_seq=seq)
        require(S.binding_of(value) == self.binding and value["range_id"] == grant_id
            and (value["participant_id"], value["incarnation"]) == (pid, inc)
            and (grant["participant_id"], grant["incarnation"], grant["request_seq"], grant["range_id"])
                == (pid, inc, seq, grant_id)
            and grant["remaining_tokens"] == grant["token_count"] and grant["state"] == "OUTSTANDING"
            and value["original_q"] == T.q_key("issue", pid, inc, seq)
            and value["original_payload_hash"] == T.payload_hash(payload)
            and grant_id == T.payload_hash(dict(payload, **self.binding)).hex()[:32]
            and value["source_revision"] <= self._source("grants", home)["revision"], D.REFUSED_RECEIPT)
        receipt = S.OPERATION_RECEIPT.decode(self.blob(value["receipt_cid"]))
        semantic = {k: receipt[k] for k in ("q", "payload_hash", "result", "affected_keys")}
        require(S.binding_of(receipt) == self.binding and receipt["q"] == value["original_q"]
            and receipt["payload_hash"] == value["original_payload_hash"] and receipt["result"] == "OK"
            and "range/" + grant_id in receipt["affected_keys"]
            and receipt["decision_digest"] == ids.sha256(cbor.encode(semantic)), D.REFUSED_RECEIPT)
        self._check_current()
        return grant, home, RecordRead(raw, self._proof("grants", home))

    def retained_terminal(self, work_id):
        from mesh.control import txn as T
        require(type(work_id) is bytes and len(work_id) == 32, D.RECORD_REJECTED)
        matches = [(p, raw) for (d, p, k), raw in self._rows.items()
                   if d == "grants" and k == "terminal-work/" + work_id.hex()]
        require(len(matches) == 1, D.REFUSED_RECEIPT, "missing or ambiguous terminal work")
        home, raw = matches[0]
        value = S.TERMINAL_WORK.decode(raw)
        grant, issue_home, issue = self._retained_issue(value["range_id"])
        require(S.binding_of(value) == self.binding and value["work_id"] == work_id
            and (value["participant_id"], value["incarnation"]) == (self.participant_id, self.incarnation)
            and issue_home == home and value["issued_range_cid"] == issue.cid
            and value["input_tokens"] <= grant["token_count"]
            and value["source_revision"] <= self._source("grants", home)["revision"], D.REFUSED_RECEIPT)
        # These retained facts are read evidence only. Productive credit and
        # effect authorization still require the G/owner conjuncts at their CAS.
        parts = self._grant_parts(grant)
        seen, completed = set(), 0
        for cid in value["receipt_cids"]:
            receipt = S.OPERATION_RECEIPT.decode(self.blob(cid))
            semantic = {k: receipt[k] for k in ("q", "payload_hash", "result", "affected_keys")}
            require(S.binding_of(receipt) == self.binding and receipt["result"] == "OK"
                and receipt["decision_digest"] == ids.sha256(cbor.encode(semantic)), D.REFUSED_RECEIPT)
            if value["terminal_kind"] == "completed":
                prefix = T.q_key("complete", value["range_id"]) + "."
                suffix = receipt["q"][len(prefix):]
                require(receipt["q"].startswith(prefix) and suffix.isascii() and suffix.isdecimal()
                    and str(int(suffix)) == suffix and int(suffix) < len(parts), D.REFUSED_RECEIPT)
                part = int(suffix)
                require(part not in seen, D.REFUSED_DUPLICATE)
                seen.add(part)
                body = dict(range_id=value["range_id"], part=part, tokens=parts[part]["tokens"])
                body["payload_hash"] = T.payload_hash(body)
                require(receipt["payload_hash"] == T.payload_hash(body)
                    and S.rest("part", value["range_id"], part) in receipt["affected_keys"], D.REFUSED_RECEIPT)
                completed += body["tokens"]
            else:
                prefix = T.q_key("abandon", self.participant_id, self.incarnation) + "."
                suffix = receipt["q"][len(prefix):].split(".")
                require(receipt["q"].startswith(prefix) and len(suffix) == 2
                    and ids.is_hex32(suffix[0]) and suffix[1].isascii() and suffix[1].isdecimal()
                    and str(int(suffix[1])) == suffix[1]
                    and "range/" + value["range_id"] in receipt["affected_keys"], D.REFUSED_RECEIPT)
                payload = dict(participant_id=self.participant_id, incarnation=self.incarnation,
                    fence_id=suffix[0], chunk=int(suffix[1]))
                require(receipt["payload_hash"] == T.payload_hash(payload), D.REFUSED_RECEIPT)
        require(value["terminal_kind"] != "completed" or completed == value["input_tokens"], D.REFUSED_RECEIPT)
        self._check_current()
        return RecordRead(raw, self._proof("grants", home))

    def _issued_record(self, grant_id):
        from mesh.data.grants import RANGE
        require(ids.is_hex32(grant_id), D.RECORD_REJECTED)
        if any(d == "grants" and k == "issue/" + grant_id for d, _, k in self._rows):
            return self._retained_issue(grant_id)
        candidates = []
        for (domain, partition, key), raw in self._rows.items():
            if domain != "grants" or not (key.startswith("request-index/") or key.startswith("replay/grant-results/")):
                continue
            self._source(domain, partition)
            value = cbor.decode(raw)
            saved = value.get("replies", []) if key.startswith("request-index/") else [value]
            for entry in saved:
                grant = entry.get("range", {})
                if grant.get("range_id") != grant_id:
                    continue
                RANGE.validate(grant)
                from mesh.control import txn as T
                from mesh.data.grants import DataAuthority
                # Bind the enclosing retention key as well as the nested row.
                pid, inc, seq = grant["participant_id"], grant["incarnation"], grant["request_seq"]
                expected = (S.rest("request-index", pid, inc) if key.startswith("request-index/") else
                    S.rest("replay", "grant-results", DataAuthority.scope(pid, inc), seq))
                require(key == expected and entry.get("request_seq") == seq, D.REFUSED_RECEIPT)
                rid = T.payload_hash(dict(participant_id=pid, incarnation=inc, request_seq=seq, **self.binding)).hex()[:32]
                require(rid == grant_id and (pid, inc) == (self.participant_id, self.incarnation), D.REFUSED_BINDING)
                require(grant["remaining_tokens"] == grant["token_count"] and grant["state"] == "OUTSTANDING",
                        D.REFUSED_RECEIPT, "retained issue is not the original range")
                require(set(entry) == {"request_seq", "range", "body"} and entry["body"] ==
                    dict(v=1, range_id=grant_id, served=grant["issued_clock"], issued_clock=grant["issued_clock"],
                         clock_seq=grant["clock_seq"], aggregate_seq=grant["clock_seq"], shard=0), D.REFUSED_RECEIPT)
                candidates.append((cbor.decode(cbor.encode(grant)), partition,
                    RecordRead(raw, self._proof(domain, partition))))
        require(len(candidates) == 1, D.REFUSED_RECEIPT, "missing or ambiguous retained issue")
        self._check_current()
        return candidates[0]

    def _completion_receipt(self, grant_id, part, *, home):
        from mesh.control import txn as T
        q = T.q_key("complete", grant_id, part)
        matches = []
        for (domain, partition, key), raw in self._rows.items():
            if domain != "grants" or partition != home:
                continue
            if key == "op/" + q:
                matches.append((S.OPERATION_RECEIPT.decode(raw), RecordRead(raw, self._proof(domain, partition))))
            elif key.startswith(S.rest("replay", "archive", T.archive_bucket(q)) + "/"):
                for entry in T.decode_archive_page(raw):
                    if entry["q"] == q:
                        require(type(entry["revision"]) is int and 0 < entry["revision"] <=
                                self._source(domain, partition)["revision"], D.REFUSED_RECEIPT)
                        matches.append((S.OPERATION_RECEIPT.decode(entry["receipt"]),
                            RecordRead(raw, self._proof(domain, partition))))
        require(len(matches) == 1, D.REFUSED_RECEIPT, "completion receipt missing or ambiguous")
        return matches[0]

    def terminal_work(self, grant_id, parts):
        """Completed input-token facts, including after range/part deletion.

        These facts do not claim productive unmasked tokens or FAA authority.
        """
        from mesh.control import txn as T
        require(type(parts) in (list, tuple) and bool(parts) and
            all(type(p) is int and p >= 0 for p in parts) and len(set(parts)) == len(parts), D.RECORD_REJECTED)
        grant, home, issued = self._issued_record(grant_id)
        sealed = self._grant_parts(grant)
        require(len(sealed) == grant["part_count"] and ids.cid(cbor.encode(sealed)) == grant["tile_parts_cid"]
                and sum(p["tokens"] for p in sealed) == grant["token_count"], D.REFUSED_DIGEST)
        records, total = [issued], 0
        for part in sorted(parts):
            require(part < len(sealed), D.REFUSED_LIMIT)
            receipt, record = self._completion_receipt(grant_id, part, home=home)
            body = dict(range_id=grant_id, part=part, tokens=sealed[part]["tokens"])
            body["payload_hash"] = T.payload_hash(body)
            semantic = {k: receipt[k] for k in ("q", "payload_hash", "result", "affected_keys")}
            require(S.binding_of(receipt) == self.binding and receipt["q"] == T.q_key("complete", grant_id, part)
                    and receipt["result"] == "OK" and receipt["payload_hash"] == T.payload_hash(body)
                    and S.rest("part", grant_id, part) in receipt["affected_keys"]
                    and receipt["decision_digest"] == ids.sha256(cbor.encode(semantic)), D.REFUSED_RECEIPT)
            records.append(record)
            total += body["tokens"]
        self._check_current()
        return TerminalWork(cbor.encode(grant), tuple(records), total, self.head_cid)

    def clock_source(self):
        from mesh.data.grants import COUNTERS
        partitions = {s["partition"] for s in self._sources if s["domain"] == "grants"}
        if partitions != {"0"}:
            from mesh.control.services.shard_clock import AGGREGATE, AGGREGATE_KEY, COUNTS
            aggregate = self.record("grants", AGGREGATE_KEY, AGGREGATE)
            row = aggregate.value
            require({s["partition"] for s in row["sources"]} == partitions and
                    len(row["sources"]) == len(partitions), D.REFUSED_RECEIPT)
            from mesh.control.genesis import verify_cluster_map
            routes = cbor.decode(self.blob(self._run["route_map_cid"]))
            mapping = cbor.decode(self.blob(self._run["cluster_map_cid"]))
            verify_cluster_map(mapping, self._run, routes)
            for source in row["sources"]:
                proof = self._source("grants", source["partition"])
                counter = self.record("grants", "counters", COUNTERS, partition=source["partition"]).value
                routes_for_source = [r for r in mapping["routes"] if
                    (r["domain"], r["partition"]) == ("grants", source["partition"])]
                require(len(routes_for_source) == 1, D.REFUSED_BINDING, "clock route cover differs")
                route = routes_for_source[0]
                require(source["lineage_id"] == self.binding["lineage_id"] and 0 < source["revision"] <= proof["revision"]
                        and source["cluster_id"] == route["cluster_id"] and source["clock_seq"] == counter["clock_seq"]
                        and all(source[k] == counter[k] for k in COUNTS), D.REFUSED_RECEIPT)
                require(counter["served"] == sum(counter[k] for k in COUNTS[1:]), D.RECORD_REJECTED)
            require(all(row[k] == sum(s[k] for s in row["sources"]) for k in COUNTS), D.REFUSED_RECEIPT)
            self._check_current()
            return dict(v=1, clock_seq=row["clock_seq"], aggregate_seq=row["clock_seq"], served=row["served"],
                shard=0, revision=aggregate.proof.revision)
        from mesh.data.clock import fleet_clock_suffixes, fleet_shard_count, fleet_token_clock
        # Every shard's counters row is proven under the one signed ``grants/0`` source of this
        # head, so the records below are one consistent cut.
        results = [self.record("grants", suffix, COUNTERS)
                   for suffix in fleet_clock_suffixes(fleet_shard_count(self._run))]
        revision = results[0].proof.revision
        require(all(res.proof.revision == revision for res in results), D.REFUSED_RECEIPT,
                "shard counters proven at different revisions")
        return fleet_token_clock((res.value for res in results), revision=revision,
                                 mismatch_message="allocation accounting mismatch")

    def _relay_candidates(self):
        cached = getattr(self, "_cached_relay_candidates", None)
        if cached is not None:
            self._check_current()
            return cached
        result = S.RELAY_SET.decode(envelope.verify("relay-set", self.blob(self._head["relay_set_cid"]),
            lambda kid: self.keeper.trust.control_service_key(self.binding["lineage_id"], kid)).body_bytes)
        for entry in result["entries"]:
            require(entry["status"] == "active" and
                ("relays", "0", "fence/relay/" + entry["peer_id"].hex()) not in self._rows, D.REFUSED_AUTH)
        self._check_current()
        self._cached_relay_candidates = result
        return result

    def _verify_current_relay(self, entry, proof=None):
        # V2 requires the original current eligibility proof and live lease;
        # accepted metadata alone cannot supply this input.
        if self._run["v"] == 2:
            from mesh.control.relay_sessions import RELAY_AUTH, RELAY_SESSION
            from mesh.runtime.backbone.dyn_relay.projection import EligibleRelay
            require(callable(getattr(self.keeper, "verify_relay_read", None)), D.RETRY_UNAVAILABLE,
                "trustfix current accepted eligibility adapter missing")
            if proof is None:
                scoped = getattr(self.keeper,'verify_relay_read_at_cut',None)
                if callable(scoped):
                    proof = scoped(self,entry['peer_id'],head_cid=self.head_cid,
                        deadline=self.budget.deadline,cancel=self.budget.cancel)
                else:
                    proof = self.keeper.verify_relay_read(entry["peer_id"], head_cid=self.head_cid,
                        deadline=self.budget.deadline, cancel=self.budget.cancel)
            require(type(proof) is EligibleRelay, D.REFUSED_AUTH, "current typed relay evidence required")
            require(proof.head_cid == self.head_cid and proof.peer_id == entry["peer_id"]
                    and proof.term == entry["term"] and proof.role_cert_cid == entry["role_cert_cid"]
                    and proof.lease_id > 0 and 0 < proof.source_revision <= self._source("relays", "0")["revision"],
                    D.REFUSED_AUTH)
            auth = self.record("relays", S.rest("relay-auth", entry["peer_id"]), RELAY_AUTH).value
            session = self.record("relays", S.rest("relay-sess", entry["peer_id"]), RELAY_SESSION).value
            require(auth["peer_id"] == session["peer_id"] == proof.peer_id and auth["pubkey"] == proof.pubkey
                    and ids.peer_id(proof.pubkey) == proof.peer_id and auth["term"] == session["term"] == proof.term
                    and auth["lease_id"] == session["lease_id"] == str(proof.lease_id), D.REFUSED_AUTH,
                    "relay proof differs from accepted auth/session lease")
        self._check_current()

    def current_relay(self, peer):
        """Authenticate the requested relay using its original live evidence."""
        result = self._relay_candidates()
        entries = [entry for entry in result["entries"] if entry["peer_id"] == peer]
        require(len(entries) == 1,D.NOT_IN_RELAY_SET)
        self._verify_current_relay(entries[0])
        return entries[0]

    def relay_set(self):
        result = self._relay_candidates()
        self._verify_relay_entries(result['entries'])
        self._check_current()
        return result

    def current_relays(self, peers, *, exact=False):
        """Independent original native proofs for requested peers in ONE cut."""
        require(type(peers) is list and 0 < len(peers) <= 7
            and all(type(peer) is bytes for peer in peers)
            and len(set(peers)) == len(peers),D.NOT_IN_RELAY_SET)
        candidates = {entry['peer_id']:entry for entry in self._relay_candidates()['entries']}
        require(set(peers) <= set(candidates),D.NOT_IN_RELAY_SET)
        entries = [candidates[peer] for peer in peers]
        self._verify_relay_entries(entries,exact=exact)
        self._check_current()
        return entries

    def exact_relay_transcripts(self):
        """Return the signed Get replies from this call's physical replica checks."""
        entries = self._relay_candidates()['entries']
        peers = [entry['peer_id'] for entry in entries]
        require(0 < len(peers) <= 7 and len(set(peers)) == len(peers), D.NOT_IN_RELAY_SET)
        proofs = self._verify_relay_entries(entries, exact=True)
        transcripts = tuple(proofs[peer].native_transcript for peer in peers)
        require(all(type(raw) is bytes and raw for raw in transcripts), D.REFUSED_RECEIPT)
        self._check_current()
        return transcripts

    def _verify_relay_entries(self, entries, *, exact=False):
        proofs = {}
        batch = getattr(self.keeper,'verify_relay_reads',None)
        scoped = getattr(self.keeper,'verify_relay_reads_at_cut',None)
        if exact:
            scoped = getattr(self.keeper,'verify_exact_relay_reads_at_cut',None)
            require(self._run['v'] == 2 and callable(batch) and callable(scoped),D.REFUSED_AUTH)
        if self._run['v'] == 2 and callable(batch):
            from mesh.runtime.backbone.dyn_relay.projection import EligibleRelay
            peers = tuple(entry['peer_id'] for entry in entries)
            context = dict(head_cid=self.head_cid,deadline=self.budget.deadline,cancel=self.budget.cancel)
            proofs = scoped(self,peers,**context) if callable(scoped) else batch(peers,**context)
            require(type(proofs) is dict and set(proofs) == set(peers)
                and all(type(proof) is EligibleRelay for proof in proofs.values()),D.REFUSED_AUTH)
        for entry in entries:
            self._verify_current_relay(entry,proofs.get(entry['peer_id']))
        return proofs

    def request(self, kind, selector, *, version=1):
        return S.READ_REQUESTS.validate(dict(v=version, **self.binding, participant_id=self.participant_id,
            incarnation=self.incarnation, head_cid=self.head_cid, kind=kind, selector=selector))

    def result(self, request):
        """Schema-owned wire result from this live accepted cut (no new authority)."""
        S.READ_REQUESTS.validate(request)
        expected = self.request(request["kind"],request["selector"],version=request["v"])
        require(all(request[k] == v for k, v in expected.items() if k != 'head_cid'),
                D.REFUSED_BINDING, "request differs from current cut")
        require(request['head_cid'] == self.head_cid,D.HEAD_BELOW_FLOOR,
                'requested head is no longer the current accepted cut')
        kind, sel = request["kind"], request["selector"]
        if kind in ("policy", "relay-set", "corpus-manifest", "member", "member-table"):
            domain = "relays" if kind == "relay-set" else "services"
            cid = {"policy": self._head["policy_cid"], "relay-set": self._head["relay_set_cid"],
                "corpus-manifest": self._run.get("corpus_manifest_cid"),
                "member": sel.get("table_cid"), "member-table": sel.get("table_cid")}[kind]
            label = "corpus-member-table" if kind in ("member", "member-table") else kind
            require(cid is not None and (kind == "policy" or {"cid": cid, "record": label} in self._dependencies),
                    D.REFUSED_RECEIPT)
            raw, proof = self.blob(cid), self._proof(domain, "0", "dependency")
            if kind == "corpus-manifest":
                self.corpus_manifest()
            elif kind in ("member", "member-table"):
                table = CorpusMemberTable(raw, lambda kid:
                    self.keeper.trust.control_service_key(self.binding["lineage_id"], kid))
                table.bind(self.corpus_manifest(), self._run)
                if kind == "member":
                    require(any(m["name"] == sel["name"] for m in table.body["members"]), D.REFUSED_STATE,
                            "member absent from signed table")
            elif kind == "relay-set":
                self.relay_set()
        else:
            key, domain = H.read_row_key(request)
            if domain == "ownership":
                partition = sel["partition"] if kind == "relay-copy" else self._home(sel["block"])
            elif kind == "issued-range":
                grant, partition, _ = self._retained_issue(sel["range_id"])
                require((sel["participant_id"], sel["incarnation"]) ==
                    (grant["participant_id"], grant["incarnation"]), D.REFUSED_BINDING)
            elif kind == "terminal-work":
                partition = self.retained_terminal(sel["work_id"]).proof.partition
            else:
                partition = "0"
            proof = self._proof(domain, partition, "absence" if kind == "head-absence" else "row")
            raw = self._rows.get((domain, partition, key))
            if kind == "head-absence":
                require(raw is None, D.REFUSED_STATE, "head exists")
            else:
                require(raw is not None, D.REFUSED_STATE, "stable source miss")
                if kind == "own":
                    self.ownership(sel["block"])
                elif kind == "attempt":
                    self.attempt(sel["block"])
                elif kind == "serving":
                    self.serving(sel["kind"], sel["object_id"], sel["caller_epoch"])
                elif kind == "current-member":
                    self.current_participant(sel["participant_id"])
                elif kind in ("range", "grant"):
                    self.lookup_range(sel["range_id"])
                elif kind == "completion":
                    self.completion(sel["range_id"], sel["part"])
                elif kind == "clock":
                    require({s["partition"] for s in self._sources if s["domain"] == "grants"} == {"0"},
                            D.REFUSED_RECEIPT, "schema-owned aggregate clock selector required")
                    self.clock_source()
                elif kind == "counter":
                    from mesh.data.grants import COUNTERS
                    row = COUNTERS.decode(raw)
                    require(row["served"] == row["completed"] + row["abandoned"] + row["outstanding"], D.RECORD_REJECTED)
                elif kind == "head":
                    self.head(sel["block"])
                elif kind == "owner-evidence":
                    self.owner_evidence(sel["participant_id"], sel["incarnation"])
                elif kind == "session":
                    self.session(sel["participant_id"], sel["incarnation"])
                elif kind == "sharded-clock":
                    self.clock_source()
                elif kind == "request-index":
                    require((sel["participant_id"], sel["incarnation"]) ==
                        (self.participant_id, self.incarnation), D.WRONG_INCARNATION)
                elif kind == "relay-eligibility":
                    self.current_relay(sel["peer_id"])
                    value = S.RELAY_ELIGIBILITY_SOURCE.decode(raw)
                    require(value["peer_id"] == sel["peer_id"], D.REFUSED_BINDING)
        result = dict(request, proof=dict(v=1, mode=proof.mode, bundle_cid=proof.bundle_cid,
            source_vector_cid=proof.source_vector_cid, dependency_vector_cid=proof.dependency_vector_cid,
            domain=proof.domain, partition=proof.partition, lineage_id=proof.lineage_id,
            revision=proof.revision, digest=proof.digest))
        if raw is not None:
            result["record_cid"] = ids.cid(raw)
            if len(cbor.encode(dict(result, record_bytes=raw))) <= S.CONTROL_BYTES:
                result["record_bytes"] = raw
        S.READ_RESULTS.validate(result)
        self._check_current()
        return result

    def verify_result(self, result, *, request):
        S.READ_RESULTS.validate(result)
        expected = self.result(request)
        require(all(result.get(k) == v for k, v in expected.items() if k != "record_bytes"),
                D.REFUSED_BINDING, "result identity/source differs from request cut")
        if "record_cid" not in expected:
            return None
        raw = expected.get("record_bytes")
        if raw is None:
            raw = self.blob(expected["record_cid"])
        require("record_bytes" not in result or result["record_bytes"] == raw, D.REFUSED_DIGEST)
        self._check_current()
        return raw

    def _grant_parts(self, grant):
        """Resolve sealed grant part descriptors for either tile_exporter or canon_server runs."""
        if S.data_source_of(self._run) == S.DATA_SOURCE_CANON_SERVER:
            from mesh.data.canon_authority_state import canon_parts_from_interval
            return canon_parts_from_interval(grant["visit_interval"])
        return self.corpus_manifest().parts(grant["visit_interval"])

    def corpus_manifest(self):
        require("corpus_manifest_cid" in self._run, D.REFUSED_PREDECESSOR, "run has no corpus")
        raw = self.blob(self._run["corpus_manifest_cid"])
        manifest = CorpusManifest(raw, lambda kid: self.keeper.trust.control_service_key(self.binding["lineage_id"], kid))
        require(S.binding_of(manifest.body) == self.binding, D.WRONG_RUN)
        return manifest

    def corpus_members(self, cid, *, seq_len):
        require({"cid": cid, "record": "corpus-member-table"} in self._dependencies,
                D.REFUSED_RECEIPT, "member table not in accepted dependencies")
        table = CorpusMemberTable(self.blob(cid), lambda kid:
            self.keeper.trust.control_service_key(self.binding["lineage_id"], kid))
        require(type(seq_len) is int and seq_len > 0, D.REFUSED_BINDING)
        table.bind(self.corpus_manifest(), self._run, seq_len=seq_len)
        self._check_current()
        return table


class CommittedReads:
    """Services mount this adapter over their live keeper and closure store."""

    def __init__(self, keeper, *, fetch=None):
        self.keeper, self.fetch, self.cache = keeper, fetch, CidCache()
        self._request_cut = ContextVar('committed-read-request-cut', default=None)

    @contextmanager
    def request_scope(self):
        """Share ONE immutable closure between Get and its result verifier.

        A physical read may stage its cut before the final adoption pin. All
        result, floor, budget and live attestation checks still run. No cut
        survives the handler or crosses a concurrent/nested request.
        """
        token = self._request_cut.set([])
        try:
            with cbor.decoding_scope():
                yield
        finally:
            self._request_cut.reset(token)

    def prepare_request(self, request, **context):
        """Build the original request cut before pinning both live attestations."""
        require(self._request_cut.get() == [], D.REFUSED_BINDING, "fresh request scope required")
        self._cut(expected_head=request['head_cid'], **context)

    def _cut(self, *, binding, participant_id, incarnation, deadline, cancel=None, expected_head=None):
        scope = self._request_cut.get()
        identity = (read_binding(binding), participant_id, incarnation, deadline)
        if scope:
            original, original_cancel, cut = scope
            require(identity == original and cancel is original_cancel, D.REFUSED_BINDING,
                    'read verification changed the original request context')
            cut._check_current()
            return cut
        cut = CommittedReadCut(self.keeper, binding=binding, participant_id=participant_id,
            incarnation=incarnation, budget=ReadBudget(deadline, cancel), fetch=self.fetch, cache=self.cache,
            expected_head=expected_head)
        if scope is not None:
            scope.extend((identity, cancel, cut))
        return cut

    def get(self, request, **context):
        # Validate one immutable local closure in one accepted-head critical
        # section. Otherwise every original per-blob current/floor check can
        # queue behind a complete unrelated background authentication cut.
        # All those checks, signatures, sources and the original budget still
        # run under the SAME reentrant adoption lock; none is cached or omitted.
        budget = ReadBudget(context['deadline'],context.get('cancel'))
        with budget.locked(getattr(self.keeper,'_lock',nullcontext())):
            S.READ_REQUESTS.validate(request)
            accepted = self.keeper.current()
            require(type(accepted) is H.Accepted,D.HEAD_STALE)
            binding = read_binding(context['binding'])
            require(S.binding_of(accepted.head) == binding,D.WRONG_RUN)
            expected = dict(binding,participant_id=context['participant_id'],incarnation=context['incarnation'])
            require(all(request[k] == v for k,v in expected.items()),D.REFUSED_BINDING)
            # A pinned request for another head cannot produce a proof. Refuse
            # it before rebuilding the entire closure, while holding the same
            # adoption lock. Matching requests still run every original check.
            require(request['head_cid'] == accepted.head_cid,D.HEAD_BELOW_FLOOR)
            return self._cut(**context).result(request)

    def verify_result(self, result, *, request, **context):
        budget = ReadBudget(context['deadline'],context.get('cancel'))
        with budget.locked(getattr(self.keeper,'_lock',nullcontext())):
            return self._cut(**context).verify_result(result, request=request)
