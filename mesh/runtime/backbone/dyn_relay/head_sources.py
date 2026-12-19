"""Read the complete closed A1 head source set without unrelated replay rows."""

from mesh.control import cache_budget as _cb, heads
from mesh.control.client import Compacted, EtcdControlStore, StoreError, StoreUnavailable
from mesh.control import schema as S, txn as T
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace


def canonical_endpoints(endpoints):
    """Endpoint identity is the canonical CBOR set of complete service maps.

    Array permutations do not change authority. Duplicate complete endpoints
    are refused, and service/transport/network IDs remain part of identity.
    Received signed arrays are never rewritten.
    """
    encoded = [cbor.encode(e) for e in endpoints]
    if len(encoded) != len(set(encoded)):
        raise DynError(D.CERT_INVALID, "duplicate endpoint")
    return tuple(cbor.sorted_set(encoded))


def _relay_identity(record):
    return {k: canonical_endpoints(v) if k in ("public_endpoints", "backend_endpoints") else v
            for k, v in record.items() if k not in ("term", "peer_seq")}


def _relay_successor(old, row):
    if row["term"] < old["term"] or row["peer_seq"] < old["peer_seq"]:
        raise DynError(D.REFUSED_TERM, "relay floor regressed")
    if row["term"] == old["term"]:
        before, after = _relay_identity(old), _relay_identity(row)
        # T-50 changes the registry term with committed endpoints. Peer-record
        # renewal in the same term may raise seq/load, not registry authority.
        if before != after:
            raise DynError(D.REFUSED_TERM, "relay authority changed without a new term/peer sequence")


def _successor(previous, current):
    """Additional relay/voter floors; HeadAcceptor owns head/vector succession."""
    ph, prs, pvl, prows = previous
    ch, crs, cvl, crows = current
    if ch["lineage_id"] != ph["lineage_id"]:
        # HeadAcceptor verifies the root-linked succession and absolute floor.
        return
    if crs["set_seq"] < prs["set_seq"] or (crs["set_seq"] == prs["set_seq"] and crs != prs):
        raise DynError(D.REFUSED_PREDECESSOR, "RelaySet sequence regressed or forked")
    if (cvl["membership_revision"] < pvl["membership_revision"]
            or cvl["membership_revision"] == pvl["membership_revision"]
            and {k: v for k, v in cvl.items() if k != "seq"} != {k: v for k, v in pvl.items() if k != "seq"}):
        raise DynError(D.REFUSED_PREDECESSOR, "voter membership regressed or forked")
    by_peer = {r["peer_id"]: r for r in crows}
    for old in prows:
        row = by_peer.get(old["peer_id"])
        if row is None:
            raise DynError(D.REFUSED_TERM, "relay floor regressed or disappeared")
        _relay_successor(old, row)


class RelayHeadAcceptor(heads.HeadAcceptor):
    """Live HeadAcceptor with relay floors derived from its durable head closure.

    All gone/draining rows remain in that closure, so removal cannot erase a
    peer's term floor. No second floor file or process-local authority exists.
    Publishers must retain the persisted floor head's closure across restart.
    """

    def __init__(self, *args, **kwargs):
        self.current_lock = threading.RLock()
        super().__init__(*args, **kwargs)

    @staticmethod
    def _state(raw, fetch):
        def blob(cid):
            data = fetch(cid)
            if data is None:
                raise DynError(D.RETRY_UNAVAILABLE, "persisted head closure unavailable")
            if ids.cid(data) != cid:
                raise DynError(D.REFUSED_DIGEST, "persisted head closure differs")
            return data
        h = S.CONTROL_HEAD.decode(envelope.open_envelope(raw)["body"])
        rs = S.RELAY_SET.decode(envelope.open_envelope(blob(h["relay_set_cid"]))["body"])
        vl = S.VOTER_LIST.decode(envelope.open_envelope(blob(h["voter_list_cid"]))["body"])
        bundle = S.HEAD_BUNDLE.decode(blob(h["head_bundle_cid"]))
        rows = []
        for element in cbor.decode(blob(bundle["snapshot_cid"])):
            if (element["domain"], element["partition"]) == ("relays", "0") and element["k"].startswith("relay/"):
                row = S.RELAY_RECORD.decode(element["row"])
                if element["k"] != "relay/" + row["peer_id"].hex():
                    raise DynError(D.REFUSED_BINDING, "relay identity differs from source path")
                rows.append(row)
        if cbor.sorted_iarray([r for r in rows if r["status"] == "active"], ("peer_id",)) != rs["entries"]:
            raise DynError(D.REFUSED_DIGEST, "RelaySet differs from committed source rows")
        return h, rs, vl, rows

    def offer(self, head_env, *, fetch, served_by, receipt_ms):
        with self.current_lock:
            # Native rule 5 MUST observe authenticated conflicting envelopes
            # before any closure preflight can refuse them. The document hook
            # below runs after that observation and before floor adoption.
            candidates = ([self.adopted.head_env] if self.adopted else []) + list(self._envs.values())
            candidates += [bytes.fromhex(raw) for raw in self._adopted_envs_hex]
            previous = next((raw for raw in candidates
                if self.floor is not None and ids.cid(raw) == self.floor.head_cid), None)
            if self.floor is not None and previous is None:
                raise DynError(D.RETRY_UNAVAILABLE, "persisted floor head unavailable")
            self._pending_relay_check = (head_env, fetch, previous)
            try:
                return super().offer(head_env, fetch=fetch, served_by=served_by, receipt_ms=receipt_ms)
            finally:
                self._pending_relay_check = None

    def _verify_doc(self, fetch, cid, record, schema, key, ctx):
        pending = self._pending_relay_check
        if pending is not None:
            self._pending_relay_check = None
            raw, read_blob, previous = pending
            new = self._state(raw, read_blob)
            if previous is not None:
                _successor(self._state(previous, read_blob), new)
        return super()._verify_doc(fetch, cid, record, schema, key, ctx)


class HeadSources:
    def __init__(self, store, run_id):
        self.store, self.run_id = store, run_id
        self.root = f"/{run_id}/"

    def __getattr__(self, name):
        return getattr(self.store, name)

    def range_prefix(self, prefix, *, revision=0, page=500):
        if prefix != self.root:
            return self.store.range_prefix(prefix, revision=revision, page=page)
        for attempt in range(3):
            try:
                return self._range_prefix_once(revision=revision, page=page)
            except Compacted:
                if revision != 0 or attempt == 2:
                    raise

    def _range_prefix_once(self, *, revision=0, page=500):
        # [DECISION] A1's exporter consumes exactly these source prefixes,
        # every partition lineage, and services/0 policy. Read all of them
        # from quorum at the same pinned revision for both export and its
        # independent re-derivation, including schema's read-source cover.
        # Unrelated replay/artifact rows need not be transferred or decoded.
        cut = revision or self.store.revision()
        parts = tuple(getattr(self.store, "partitions", S.all_partitions(self.run_id)))
        pol_row, _ = self.store.get(S.Partition(self.run_id, "services").key("policy"), revision=cut)
        policy = S.POLICY_COPIES.decode(pol_row.value) if pol_row is not None else None
        legacy_grants = heads.legacy_grants_cut_enabled(policy)
        preserve_training = heads.legacy_grants_archive_scan_required(policy) if legacy_grants else False
        from mesh.control import learner_tier as _LT
        learner_tier_on = _LT.is_enabled(policy)
        is_etcd = isinstance(self.store, EtcdControlStore)
        ext_cache = is_etcd and heads._extended_archive_cache_enabled()
        cpu_r1_active = heads.cpu_r1_export(policy)
        prefixes = {
            p.key(suffix)
            for domains, suffix in heads.SNAPSHOT_SOURCES.values()
            for p in parts
            if p.domain in domains
        }
        prefixes.add(S.Partition(self.run_id, "relays").key("relay/"))
        for p in parts:
            if learner_tier_on and p.domain == "members":
                prefixes.add(p.key(f"{_LT.PREFIX_LEARNER_VOUCH}/"))
                prefixes.add(p.key(_LT.KEY_REVOCATION_EPOCH))
            for pfx in heads.READ_SOURCE_PREFIXES.get(p.domain, ()):
                if learner_tier_on and _LT.head_excludes_key(policy, p.domain, pfx):
                    continue
                if legacy_grants and p.domain == "grants" and pfx == "replay/":
                    prefixes.add(p.key("replay/index/"))
                    if preserve_training and not ext_cache:
                        prefixes.add(p.key("replay/archive/"))
                elif ext_cache and p.domain == "grants" and pfx in ("replay/", "archive/"):
                    continue
                else:
                    prefixes.add(p.key(pfx))
        prefixes.update(p.key(prefix) for p in parts
                        for prefix in heads.V2_EFFECT_SOURCE_PREFIXES.get(p.domain, ())
                        if not (learner_tier_on and _LT.head_excludes_key(policy, p.domain, prefix)))
        # Services op/ is bounded by the live replay window; services replay/archive/
        # can hold tens of thousands of housekeeping pages (0 kept by services_replay_source)
        # and is resolved below via keys_only + MVCC page-key cache.
        prefixes.update(p.key("op/") for p in parts if p.domain == "services")
        # Relay lease and retained Q evidence are separate source namespaces.
        relay_full_prefixes = ("relay-auth/", "relay-sess/") if ext_cache else ("relay-auth/", "relay-sess/", "op/", "replay/")
        prefixes.update(p.key(prefix) for p in parts if p.domain == "relays"
                        for prefix in relay_full_prefixes)
        rows = []
        for source in sorted(prefixes):
            rows.extend(self.store.range_prefix(source, revision=cut, page=page)[0])
        keys_page = max(page, heads._KEYS_ONLY_PAGE)
        for p in parts:
            if p.domain != "services":
                continue
            arch_prefix = p.key("replay/archive/")
            if is_etcd:
                batch_sz = T.Txn(p).max_ops
                kept = heads.resolve_services_archive_rows(
                    self.store,
                    p,
                    revision=cut,
                    batch_size=batch_sz,
                )
                rows.extend(kept.values())
            else:
                rows.extend(self.store.range_prefix(arch_prefix, revision=cut, page=page)[0])
        if ext_cache:
            for p in parts:
                batch_sz = T.Txn(p).max_ops
                if p.domain == "relays":
                    for rel_pfx in ("op/", "replay/"):
                        inv, actual = self.store.range_prefix(
                            p.key(rel_pfx), revision=cut, page=keys_page, keys_only=True
                        )
                        if actual != cut:
                            raise DynError(D.REFUSED_RECEIPT, "relays replay inventory revision differs")
                        if inv:
                            kept = heads.fetch_filtered_archive_rows(
                                self.store,
                                [(r, p.suffix_of(r.key)) for r in inv],
                                revision=cut,
                                batch_size=batch_sz,
                                predicate=lambda s, raw: heads._source_key(
                                    "relays", s, version=2, cpu_r1=cpu_r1_active, sharded=True, raw=raw
                                ),
                                predicate_tag="relays_source",
                            )
                            rows.extend(kept.values())
                elif p.domain in ("ownership", "placement", "members") and cpu_r1_active:
                    inv, actual = self.store.range_prefix(
                        p.key("replay/archive/"), revision=cut, page=keys_page, keys_only=True
                    )
                    if actual != cut:
                        raise DynError(D.REFUSED_RECEIPT, f"{p.domain} archive inventory revision differs")
                    if inv:
                        if p.domain == "members":
                            pred, tag = (lambda _s, _raw: True), "keep_all"
                        else:
                            dom = p.domain
                            pred, tag = (
                                lambda s, raw, _d=dom: heads.cpu_retirement_source(_d, s, raw=raw)
                            ), f"cpu_retire:{dom}"
                        kept = heads.fetch_filtered_archive_rows(
                            self.store,
                            [(r, p.suffix_of(r.key)) for r in inv],
                            revision=cut,
                            batch_size=batch_sz,
                            predicate=pred,
                            predicate_tag=tag,
                        )
                        rows.extend(kept.values())
                elif p.domain == "grants" and not legacy_grants:
                    for gr_pfx in ("replay/", "archive/"):
                        inv, actual = self.store.range_prefix(
                            p.key(gr_pfx), revision=cut, page=keys_page, keys_only=True
                        )
                        if actual != cut:
                            raise DynError(D.REFUSED_RECEIPT, "grants archive inventory revision differs")
                        arch_items = []
                        direct_keys = []
                        for r in inv:
                            suf = p.suffix_of(r.key)
                            if suf.startswith(("replay/archive/", "archive/")):
                                arch_items.append((r, suf))
                            else:
                                direct_keys.append(r.key)
                        if arch_items:
                            kept = heads.fetch_filtered_archive_rows(
                                self.store,
                                arch_items,
                                revision=cut,
                                batch_size=batch_sz,
                                predicate=lambda _s, _raw: True,
                                predicate_tag="keep_all",
                            )
                            rows.extend(kept.values())
                        for off in range(0, len(direct_keys), max(1, batch_sz)):
                            grp = direct_keys[off:off + max(1, batch_sz)]
                            found, g_actual = self.store.get_many(grp, revision=cut)
                            if g_actual != cut or any(found.get(k) is None for k in grp):
                                raise DynError(D.REFUSED_RECEIPT, "grants replay inventory differs")
                            rows.extend(found[k] for k in grp)
                elif p.domain == "grants" and legacy_grants:
                    inv, actual = self.store.range_prefix(
                        p.key("archive/"), revision=cut, page=keys_page, keys_only=True
                    )
                    if actual != cut:
                        raise DynError(D.REFUSED_RECEIPT, "grants archive inventory revision differs")
                    if inv:
                        kept = heads.fetch_filtered_archive_rows(
                            self.store,
                            [(r, p.suffix_of(r.key)) for r in inv],
                            revision=cut,
                            batch_size=batch_sz,
                            predicate=lambda _s, _raw: True,
                            predicate_tag="keep_all",
                        )
                        rows.extend(kept.values())
        if legacy_grants:
            for p in parts:
                if p.domain != "grants":
                    continue
                g_suffixes = {
                    p.suffix_of(r.key): r.value
                    for r in rows
                    if r.key.startswith(p.prefix)
                }
                fenced = heads.legacy_grants_fenced_subjects(g_suffixes)
                retained = heads.legacy_grants_retained_window(policy, g_suffixes, fenced)
                buckets: set[str] = set()
                if retained:
                    req_keys = [p.key(s) for s in sorted(retained)]
                    found, _ = self.store.get_many(req_keys, revision=cut)
                    fetched_results = {}
                    for s, fk in zip(sorted(retained), req_keys):
                        frow = found.get(fk)
                        if frow is not None:
                            rows.append(frow)
                            fetched_results[s] = frow.value
                    if fetched_results:
                        _, buckets = heads.legacy_grants_retained_complete_qs(fetched_results, retained)
                if preserve_training and ext_cache:
                    inv, actual = self.store.range_prefix(
                        p.key("replay/archive/"), revision=cut, page=keys_page, keys_only=True
                    )
                    if actual != cut:
                        raise DynError(D.REFUSED_RECEIPT, "grants archive inventory revision differs")
                    need_items = []
                    pres_items = []
                    for r in inv:
                        suf = p.suffix_of(r.key)
                        aparts = suf.split("/")
                        if len(aparts) == 4 and aparts[2] in buckets:
                            need_items.append((r, suf))
                        else:
                            pres_items.append((r, suf))
                    batch_sz = T.Txn(p).max_ops
                    if need_items:
                        rows.extend(heads.fetch_filtered_archive_rows(
                            self.store, need_items, revision=cut, batch_size=batch_sz,
                            predicate=lambda _s, _raw: True, predicate_tag="keep_all",
                        ).values())
                    if pres_items:
                        rows.extend(heads.fetch_filtered_archive_rows(
                            self.store, pres_items, revision=cut, batch_size=batch_sz,
                            predicate=heads._legacy_grants_preserved_archive_page,
                            predicate_tag="grants_preserved",
                        ).values())
                elif not preserve_training and buckets:
                    batch_sz = T.Txn(p).max_ops
                    for b in sorted(buckets):
                        if ext_cache:
                            inv, actual = self.store.range_prefix(
                                p.key(f"replay/archive/{b}/"), revision=cut, page=keys_page, keys_only=True
                            )
                            if actual != cut:
                                raise DynError(D.REFUSED_RECEIPT, "grants archive bucket revision differs")
                            if inv:
                                rows.extend(heads.fetch_filtered_archive_rows(
                                    self.store, [(r, p.suffix_of(r.key)) for r in inv],
                                    revision=cut, batch_size=batch_sz,
                                    predicate=lambda _s, _raw: True, predicate_tag="keep_all",
                                ).values())
                        else:
                            rows.extend(
                                self.store.range_prefix(p.key(f"replay/archive/{b}/"), revision=cut, page=page)[0]
                            )
        exact = [p.key("lineage") for p in parts]
        exact.extend(p.key(key) for p in parts for key in heads.READ_SOURCE_KEYS.get(p.domain, ()))
        from mesh.control import canon_corpus_policy as _CCP
        _n_grant_shards = _CCP.grant_shard_count(policy)
        if _n_grant_shards > 1:
            for p in parts:
                if p.domain == "grants":
                    for s_idx in range(1, _n_grant_shards):
                        exact.append(p.key(f"s/{s_idx}/counters"))
        exact.extend(p.key(key) for p in parts for key in ("genesis", "route", "policy"))
        for key in exact:
            row, _ = self.store.get(key, revision=cut)
            if row is not None:
                rows.append(row)
        return sorted({row.key: row for row in rows}.values(), key=lambda row: row.key), cut


@dataclass(frozen=True)
class _PreparedSource:
    key: tuple
    blobs: dict
    snapshot: tuple | None


class CurrentHead:
    """Read the current HeadAcceptor result and its complete cited trust closure.

    ``current`` must return the live persistent RelayHeadAcceptor adoption,
    never a discovery hint. Receipt-time and trust-cut checks supplement that
    acceptor's persisted head/vector/relay floors. This reader installs no CRL.
    No unverified succession or partial multi-cluster closure is inferred.
    """

    # A reader made without the constructor has no relay memory: every path is the one of the key absent.
    pure_memo = None
    _peek_encoded = None

    def __init__(self, current, fetch, trust, *, initial_relay_set_env, acceptor):
        if not isinstance(acceptor, RelayHeadAcceptor):
            raise ValueError("live RelayHeadAcceptor required")
        self.acceptor = acceptor
        self.current, self.fetch, self.trust = current, fetch, trust
        self._lock = acceptor.current_lock
        from mesh.runtime.backbone.fair_lock import FairRLock
        self._raw_preparation_lock = FairRLock()
        self._local = threading.local()
        self._request_closure = ContextVar('r1_original_head_closure',default=None)
        self._raw_preparation = ContextVar('r1_raw_head_preparation',default=None)
        self._dependency_edges = {}
        self._dependency_edges_bytes = 0
        self._last_prepared = None
        self._last_prepared_bytes = 0
        self._last_prepared_mono = 0.0
        self._floor = None
        self._lineage_floor = None
        self._relay_floor = {}
        self._set_floor = None
        # Sealed relay_tier_policy.pure_memo (mesh/control/relay_memo.py): None = off (the default).
        self.pure_memo = None
        self._peek_encoded = None       # (the acceptor's adopted object, {field: decoded copy source}, closure bytes)
        initial = self._document(initial_relay_set_env, "relay-set", S.RELAY_SET)
        if initial["set_seq"] != 1:
            raise DynError(D.CERT_INVALID, "initial RelaySet must have sequence one")
        self.initial_peers = frozenset(r["peer_id"] for r in initial["entries"])

    @contextmanager
    def verification_scope(self):
        """Share fully verified immutable closure bytes inside one original RPC.

        Every cut still checks current adoption/floors, trust, live document
        signers, CRL, time and succession. No authority result crosses requests.
        """
        if self._request_closure.get() is not None:
            yield
            return
        token = self._request_closure.set({})
        try:
            with cbor.decoding_scope():
                yield
        finally: self._request_closure.reset(token)

    _PEEK_FIELDS = ("head", "run_object", "relay_set", "voter_list", "crl", "policy")

    def _closure_key(self, a):
        if self.pure_memo is not None:
            # The copy peek() handed out on this thread: its six documents are the decoded bytes of
            # the adopted head's own canonical encodings, so this is the encoding computed below.
            last = getattr(self._local, "peeked", None)
            if last is not None and last[0] is a:
                return (a.head_cid, a.head_env, last[1])
        return (a.head_cid,a.head_env,cbor.encode({name:getattr(a,name) for name in
            ('head','run_object','relay_set','voter_list','crl','policy')}))

    def _encoded_adopted(self, accepted):
        """Sealed pure_memo: the adopted head's six documents, each encoded and decoded once per adopted
        object (the acceptor replaces the object at every adoption) under the head lock, and the canonical
        encoding of all six for the closure key."""
        held = self._peek_encoded
        if held is None or held[0] is not accepted:
            # Each document once through the canonical encoder and the strict decoder: the decoded tree is
            # what cbor.decode(cbor.encode(document)) returns, built of exact lists, maps and scalars.
            fields = {k: cbor.decode(cbor.encode(getattr(accepted, k))) for k in self._PEEK_FIELDS}
            closure = cbor.encode({name: getattr(accepted, name) for name in
                ('head','run_object','relay_set','voter_list','crl','policy')})
            held = self._peek_encoded = (accepted, fields, closure)
        return held

    @contextmanager
    def raw_preparation_scope(self, accepted, *, budget):
        """Stage immutable bytes and their original dependency proof before adoption.

        The later cut selects its actual signed head. Only the identical private
        closure can carry this calculation forward in this original role read.
        """
        if self._raw_preparation.get() is not None:
            yield
            return
        key=self._closure_key(accepted)
        verified=self._request_closure.get()
        if verified is not None and key in verified:
            # The ORIGINAL request already owns these bytes. The real cut
            # retains its existing live checks and original verification map.
            yield
            return
        # Staging remains outside adoption. Bound its CPU/disk fanout so
        # concurrent background role readers cannot all reconstruct the full
        # closure while original FAA numerical verification runs unlocked.
        # Every reader fetches its own bytes and verifies the immutable source.
        # The live checks follow under adoption. This lock holds no authority;
        # its wait spends the SAME caller deadline and cancellation budget.
        with budget.locked(self._raw_preparation_lock):
            now_mono = time.monotonic()
            prep_budget = _cb.cache_budget_bytes("head_last_prepared")
            cached = self._last_prepared if prep_budget > 0 else None
            # Sealed pure_memo: the prepared closure (the bytes of every cited blob, each checked against
            # its content id, and the cover computed from them) is a function of the closure key alone, so
            # it is kept for as long as that key is the live adoption, not for two seconds.
            if (cached is not None and cached.key == key
                    and (self.pure_memo is not None or now_mono - self._last_prepared_mono < 2.0)
                    and self._is_current(accepted)):
                prepared = cached
            else:
                blobs = self._prepare(accepted)
                budget.check()
                snapshot = self._prepare_snapshot(accepted, blobs)
                budget.check()
                prepared = _PreparedSource(key, blobs, snapshot)
                if prep_budget > 0:
                    est = sum(128 + len(v) for v in blobs.values()) + (
                        _cb.estimate_bytes(snapshot, _max_depth=3) if snapshot is not None else 0
                    )
                    if est <= prep_budget:
                        self._last_prepared = prepared
                        self._last_prepared_bytes = est
                        self._last_prepared_mono = time.monotonic()
                    else:
                        self._last_prepared = None
                        self._last_prepared_bytes = 0
                else:
                    self._last_prepared = None
                    self._last_prepared_bytes = 0
        token = self._raw_preparation.set(prepared)
        try:yield
        finally:self._raw_preparation.reset(token)

    def _prepare_snapshot(self, accepted, blobs):
        """Check the full immutable source, including every original F page."""
        if accepted.run_object["v"] != 2:
            return None

        def fetch(cid):
            raw = blobs.get(cid)
            if raw is None:
                raise DynError(D.RETRY_UNAVAILABLE, "current head closure unavailable")
            if type(raw) is not bytes:
                raise DynError(D.REFUSED_DIGEST, "immutable dependency bytes required for preparation")
            if ids.cid(raw) != cid:
                raise DynError(D.REFUSED_DIGEST, "current head closure CID differs")
            return raw

        try:
            combined, vector, deps = self._snapshot_cover(accepted, fetch)
            heads.validate_dependency_availability(deps, fetch)
            heads.validate_source_dependencies(combined, deps, fetch,
                policy_cid=accepted.head["policy_cid"], run_object=accepted.run_object)
        except (DynError, KeyError, TypeError, ValueError):
            # Repeat a malformed input in its original order under the pin.
            return None
        return combined, vector, deps

    def _document(self, raw, record, schema):
        resolver = (self.trust.current_control_service_key if getattr(self._local, "blobs", None) is not None
                    else self.trust.control_service_key)
        verified = envelope.verify(record, raw, lambda kid:
            resolver(self.trust.binding["lineage_id"], kid))
        memo = self.pure_memo
        if memo is None:
            body = schema.decode(verified.body_bytes)
        else:
            # sealed pure_memo: the decode of these exact body bytes under this schema, done once.
            # The value is shared between callers; every caller in this module only compares it.
            body = memo.get(record, verified.body_bytes)
            if body is None:
                body = schema.decode(verified.body_bytes)
                memo.put(record, bytes(verified.body_bytes), body)
        if S.binding_of(body) != S.binding_of(self.trust.binding):
            raise DynError(D.WRONG_RUN, "trust document belongs to another run")
        return body

    def blob(self, cid):
        cache = getattr(self._local, "blobs", None)
        try:
            raw = cache.get(cid) if cache is not None else self.fetch(cid)
        except (StoreError, StoreUnavailable, Compacted, ConnectionError, TimeoutError) as exc:
            raise DynError(D.RETRY_UNAVAILABLE, "current head closure unavailable") from exc
        if raw is None:
            raise DynError(D.RETRY_UNAVAILABLE, "current head closure unavailable")
        if ids.cid(raw) != cid:
            raise DynError(D.REFUSED_DIGEST, "current head closure CID differs")
        return raw

    def _prepare(self, a):
        """Fetch the immutable closure before taking TrustStore.lock (wire cut).

        Walk CID references, including nested source dependency vectors. A
        bounded closure is a prerequisite, never a cache of authorization.
        """
        blobs, pending = {}, []
        # Only dependency discovery is pure. Each traversal still fetches
        # every current body, checks its CID and cap, and the caller repeats
        # the full authenticated source and role verification. Keep one bounded
        # inventory per reader. Concurrent readers replace complete inventories.
        edge_budget = min(32 << 20, _cb.cache_budget_bytes("head_dependency_edges"))
        original_edges = self._dependency_edges if edge_budget > 0 else {}
        measured_edges = {}
        retained_bytes = 0
        packet_vectors = None

        def refs(value):
            if isinstance(value, bytes) and ids.is_cid(value):
                pending.append(value)
            elif isinstance(value, dict):
                for v in value.values():
                    refs(v)
            elif isinstance(value, list):
                for v in value:
                    refs(v)
        refs({k: a.head[k] for k in (*S.SNAPSHOT_FIELDS, "head_bundle_cid")})
        for record in a.relay_set["entries"]:
            refs(record["certificates"])
            if "probe_receipts_cid" in record:
                refs(record["probe_receipts_cid"])
        refs([member["role_cert_cid"] for member in a.voter_list["voters"] + a.voter_list["learners"]])
        while pending:
            cid = pending.pop()
            if cid in blobs:
                continue
            if len(blobs) >= 4096:
                raise DynError(D.REFUSED_LIMIT, "trust closure requires approved paging")
            raw = self.blob(cid)
            if len(raw) > heads.MAX_SNAPSHOT_BYTES:
                raise DynError(D.REFUSED_LIMIT, "trust closure object exceeds snapshot cap")
            blobs[cid] = raw
            root = cid == a.head["head_bundle_cid"] or (
                "cluster_geneses_cid" in a.run_object and cid == a.head["fence_snapshot_cid"])
            previous = original_edges.get(cid)
            if type(raw) is bytes and previous is not None and previous[0] == raw and previous[1] == root:
                pending.extend(previous[2])
                entry = previous
            else:
                try:
                    value = cbor.decode(raw)
                except (DynError, cbor.CanonicalError):
                    continue  # Opaque evidence bytes are verified by their owner.
                start = len(pending)
                if root:
                    refs(value)
                elif isinstance(value, list) and all(
                        isinstance(e, dict) and set(e) == {"cid", "record"} for e in value):
                    from mesh.control.native_faa_paging import accepted_work
                    if accepted_work(a.run_object) and any(e['record'] == 'faa-packet-data' for e in value):
                        from mesh.runtime.native_faa_work_pages import packet_vectors as physical_vectors
                        if packet_vectors is None:
                            packet_vectors = physical_vectors(a, self.blob)
                        original = packet_vectors.get(cid)
                        if original is not None:
                            if original[0] != raw:
                                raise DynError(D.REFUSED_DIGEST, 'native work dependency vector differs')
                            # Its complete bounded cover is verified by the
                            # snapshot reader. Keep this contextual resolution
                            # out of the cross-head immutable edge cache.
                            pending.extend(original[1])
                            continue
                        refs(value)
                        continue  # The certificate may be present on a subsequent head.
                    refs(value)
                elif isinstance(value, dict) and "dependencies" in value:
                    refs(value["dependencies"])
                entry = (raw, root, tuple(pending[start:]))
            cost = 192 + len(raw) + 64 * len(entry[2])
            if edge_budget > 0 and type(raw) is bytes and retained_bytes + cost <= edge_budget:
                measured_edges[cid] = entry
                retained_bytes += cost
        self._dependency_edges = measured_edges
        self._dependency_edges_bytes = retained_bytes
        return blobs

    def _is_current(self, accepted):
        live, floor = self.acceptor.adopted, self.acceptor.floor
        return (type(live) is heads.Accepted and self.current() == live == accepted
                and floor is not None and floor.head_cid == accepted.head_cid
                and floor.seq == accepted.head["seq"]
                and floor.lineage_id == accepted.head["lineage_id"]
                and floor.generation == accepted.head["lineage_generation"]
                and floor.run_genesis_id == accepted.head["run_genesis_id"]
                and accepted.head_cid not in self.acceptor.disqualified)

    def peek(self):
        """Detach the live identity for IO staging; this grants no read authority."""
        with self._lock:
            accepted = self.current()
            if type(accepted) is not heads.Accepted:
                raise DynError(D.REFUSED_AUTH, "current accepted head required")
            if self.pure_memo is None:
                a = replace(accepted, **{k: cbor.decode(cbor.encode(getattr(accepted, k)))
                    for k in ("head", "run_object", "relay_set", "voter_list", "crl", "policy")})
            else:
                # sealed pure_memo: the same detached copy (its own lists and maps), copied from the tree
                # that was encoded and decoded once per adoption
                _held, fields, closure = self._encoded_adopted(accepted)
                a = replace(accepted, **{k: cbor._copy_profile_python(fields[k]) for k in self._PEEK_FIELDS})
                self._local.peeked = (a, closure)
            if not self._is_current(a):
                raise DynError(D.HEAD_BELOW_FLOOR, "head is no longer the live adoption")
            return a

    @contextmanager
    def cut(self, *, expected=None):
        # An unscoped caller still has one bounded original trust cut. Reuse
        # pure canonical decoding inside that cut only, so its structural
        # revalidation does not repeatedly parse the identical source rows
        # while blocking unrelated current-head consumers.
        with cbor.decoding_scope():
            with self._cut(expected=expected) as accepted:
                yield accepted

    @contextmanager
    def _cut(self, *, expected=None):
        with self._lock:
            a = self.peek()
            if expected is not None and expected != a.head_cid:
                raise DynError(D.REFUSED_PREDECESSOR, "head changed while staging relay evidence")
            cache = self._request_closure.get()
            key = self._closure_key(a)
            verified = cache is not None and key in cache
            staged = self._raw_preparation.get()
            # Staging covers one immutable dependency proof. Only a completed
            # cut in this request sets verified for the entire closure.
            if verified:blobs=cache[key]
            elif staged is not None and key == staged.key:blobs=staged.blobs
            else:blobs=self._prepare(a)
            previous_blobs = getattr(self._local,'blobs',None)
            previous_verified = getattr(self._local,'verified',False)
            self._local.blobs = blobs
            self._local.verified = verified
            added = False
            try:
                with self.trust.current_head(a.head["crl_cid"], is_current=lambda: self._is_current(a)):
                    self._validate(a)
                    if cache is not None and not verified:
                        if len(cache) >= 64:
                            raise DynError(D.REFUSED_LIMIT,'original request head closure bound')
                        # A nested role lookup uses these same immutable
                        # verified bytes under this original trust/adoption
                        # lock. Its own signatures/live checks still execute.
                        cache[key] = blobs
                        added = True
                    yield a
            except BaseException:
                if added and cache.get(key) is blobs:
                    cache.pop(key)
                raise
            finally:
                self._local.blobs = previous_blobs
                self._local.verified = previous_verified
            # No authorization floor is changed until the whole trust cut closes.
            self._floor = (a.head["seq"], a.head_cid, a.voter_list["membership_revision"],
                           cbor.encode({k: v for k, v in a.voter_list.items() if k != "seq"}))
            if self._lineage_floor is not None and self._lineage_floor != a.head["lineage_id"]:
                self._relay_floor.clear()
            self._lineage_floor = a.head["lineage_id"]
            self._set_floor = (a.relay_set["set_seq"], S.RELAY_SET.encode(a.relay_set))
            self._relay_floor.update({r["peer_id"]: cbor.decode(cbor.encode(r)) for r in a.relay_set["entries"]})

    def read(self):
        with self.cut() as a:
            return a

    def verify_live_accepted(self, a, crl_raw):
        """Re-check live adoption, trust, CRL, clock, and floors for an already-verified immutable closure."""
        with self._lock:
            if not self._is_current(a):
                raise DynError(D.HEAD_BELOW_FLOOR, "head is no longer the live adoption")
            h = a.head
            if ids.cid(a.head_env) != a.head_cid:
                raise DynError(D.REFUSED_DIGEST, "accepted head was changed")
            with self.trust.current_head(h["crl_cid"], is_current=lambda: self._is_current(a)):
                verified = envelope.verify("control-head", a.head_env, lambda kid:
                    self.trust.current_control_service_key(self.trust.binding["lineage_id"], kid))
                if S.CONTROL_HEAD.decode(verified.body_bytes) != h:
                    raise DynError(D.REFUSED_DIGEST, "accepted head was changed")
                crl = self.trust.current_crl
                if crl is None or crl.envelope_bytes != crl_raw:
                    raise DynError(D.CERT_INVALID, "trust CRL differs from current head")
                now, timing = self.trust.clock(), a.run_object["timing"]
                if not -timing["max_skew"] <= now - h["time_unix_ms"] <= timing["T_stale"] + timing["max_skew"]:
                    raise DynError(D.HEAD_STALE, "current head is outside its receipt window")
                same_lineage = self._lineage_floor in (None, h["lineage_id"])
                if self._floor is not None and same_lineage:
                    seq, cid, membership, _ = self._floor
                    if h["seq"] < seq or (h["seq"] == seq and a.head_cid != cid):
                        raise DynError(D.HEAD_BELOW_FLOOR)
                    if a.voter_list["membership_revision"] < membership:
                        raise DynError(D.REFUSED_PREDECESSOR, "membership revision regressed")
                if self._set_floor is not None and same_lineage:
                    seq, _ = self._set_floor
                    if a.relay_set["set_seq"] < seq:
                        raise DynError(D.REFUSED_PREDECESSOR, "RelaySet sequence regressed or forked")
            return a

    @staticmethod
    def _snapshot_cover(a, fetch):
        """Validate the immutable bundle, every source partition and its cited pages."""
        h = a.head
        bundle = S.HEAD_BUNDLE.decode(fetch(h["head_bundle_cid"]))
        if (bundle["seq"] != h["seq"] or bundle["coherent_policy_generation"] != a.policy["policy_seq"]
                or bundle["snapshot_commitments"] != {k: h[k] for k in S.SNAPSHOT_FIELDS}):
            raise DynError(D.REFUSED_BINDING, "head bundle differs from current head")
        combined = cbor.decode(fetch(bundle["snapshot_cid"]))
        S.snapshot_bytes(combined)
        if len(combined) != bundle["snapshot_count"]:
            raise DynError(D.REFUSED_DIGEST, "head snapshot count differs")
        vector = cbor.decode(fetch(bundle["source_vector_cid"]))
        S.source_vector_bytes(vector)
        if a.run_object["v"] == 1 and {(e["domain"], e["partition"]) for e in vector} != {
                (p.domain, p.partition) for p in S.all_partitions(h["run_id"])}:
            raise DynError(D.REFUSED_BINDING, "head source cover is incomplete")
        deps = cbor.decode(fetch(bundle["dependency_vector_cid"]))
        S.dependency_vector_bytes(deps)
        if not {(h[f], rec) for f, rec in heads.CITED_DOCS} <= {(e["cid"], e["record"]) for e in deps}:
            raise DynError(D.REFUSED_RECEIPT, "cited trust dependency missing")
        if any(source["lineage_id"] != h["lineage_id"] for source in vector):
            raise DynError(D.REFUSED_DIGEST, "head source vector differs from committed rows")
        pages = {field: cbor.decode(fetch(h[field])) for field in heads.SNAPSHOT_SOURCES}
        active = [S.RELAY_RECORD.decode(e["row"]) for e in combined
                  if e["domain"] == "relays" and e["partition"] == "0" and e["k"].startswith("relay/")]
        for row in active:
            if not any(e["k"] == "relay/" + row["peer_id"].hex() and e["row"] == S.RELAY_RECORD.encode(row)
                       for e in combined if e["domain"] == "relays" and e["partition"] == "0"):
                raise DynError(D.REFUSED_BINDING, "relay source identity differs from its path")
        if cbor.sorted_iarray([r for r in active if r["status"] == "active"], ("peer_id",)) != a.relay_set["entries"]:
            raise DynError(D.REFUSED_DIGEST, "signed RelaySet differs from committed source rows")
        # The complete cover recomputes every partition digest against
        # the original combined cut and checks every actual page against
        # its selected rows, including the versioned sharded fence bundle.
        heads.validate_v2_snapshot_cover(a.run_object, vector, pages, combined, fetch=fetch,
            run_object_env=fetch(h["run_object_cid"]))
        return combined, vector, deps

    def _validate(self, a):
        h = self._document(a.head_env, "control-head", S.CONTROL_HEAD)
        if h != a.head or ids.cid(a.head_env) != a.head_cid:
            raise DynError(D.REFUSED_DIGEST, "accepted head was changed")
        for field, record, schema, value in (
            ("run_object_cid", "run-object", S.RUN_OBJECTS, a.run_object),
            ("relay_set_cid", "relay-set", S.RELAY_SET, a.relay_set),
            ("voter_list_cid", "voter-list", S.VOTER_LIST, a.voter_list),
            ("crl_cid", "crl", S.CRL_DOC, a.crl),
        ):
            if self._document(self.blob(h[field]), record, schema) != value:
                raise DynError(D.REFUSED_DIGEST, "accepted document was changed")
        policy_raw = self.blob(h["policy_cid"])
        if S.POLICY_COPIES.decode(policy_raw) != a.policy:
            raise DynError(D.REFUSED_DIGEST, "accepted policy was changed")
        S.validate_policy_binding(a.policy, a.run_object, self.blob(h["run_object_cid"]))
        if not getattr(self._local,'verified',False):
            staged = self._raw_preparation.get()
            snapshot = (staged.snapshot if staged is not None and staged.blobs is self._local.blobs
                        and staged.key == self._closure_key(a) else None)
            if snapshot is None:
                combined, vector, deps = self._snapshot_cover(a, self.blob)
            else:
                combined, vector, deps = snapshot
            if a.run_object["v"] == 2:
                heads.validate_v2_policy_closure(a.run_object, a.policy, self.blob,
                    expected_etcd_cluster_id=a.voter_list["etcd_cluster_id"],
                    root_pubkey=self.acceptor.root_pubkey,
                    expected_cluster_genesis=self.acceptor.trust.genesis(h["run_genesis_id"]))
                if "cluster_geneses_cid" in a.run_object:
                    policies = [e["row"] for e in combined if e["k"] == "policy"]
                    if len(policies) != len(vector) or any(raw != policy_raw for raw in policies):
                        raise DynError(D.REFUSED_POLICY, "source partition policy differs from accepted cut")
                if snapshot is None:
                    heads.validate_dependency_availability(deps, self.blob)
                    heads.validate_source_dependencies(combined, deps, self.blob,
                        policy_cid=h["policy_cid"], run_object=a.run_object)
                if not set(S.run_policy_dependencies(a.run_object)) <= {(e["cid"], e["record"]) for e in deps}:
                    raise DynError(D.REFUSED_RECEIPT, "sealed policy dependency missing")
        crl = self.trust.current_crl
        if crl is None or crl.envelope_bytes != self.blob(h["crl_cid"]):
            raise DynError(D.CERT_INVALID, "trust CRL differs from current head")
        now, timing = self.trust.clock(), a.run_object["timing"]
        if not -timing["max_skew"] <= now - h["time_unix_ms"] <= timing["T_stale"] + timing["max_skew"]:
            raise DynError(D.HEAD_STALE, "current head is outside its receipt window")
        if a.voter_list["seq"] != h["seq"]:
            raise DynError(D.REFUSED_PREDECESSOR, "voter list is from another head")
        same_lineage = self._lineage_floor in (None, h["lineage_id"])
        if self._floor is not None and same_lineage:
            seq, cid, membership, voter_bytes = self._floor
            if h["seq"] < seq or (h["seq"] == seq and a.head_cid != cid):
                raise DynError(D.HEAD_BELOW_FLOOR)
            if a.voter_list["membership_revision"] < membership:
                raise DynError(D.REFUSED_PREDECESSOR, "membership revision regressed")
            if (a.voter_list["membership_revision"] == membership
                    and cbor.encode({k: v for k, v in a.voter_list.items() if k != "seq"}) != voter_bytes):
                raise DynError(D.REFUSED_PREDECESSOR, "voter identity changed without a membership revision")
        set_bytes = S.RELAY_SET.encode(a.relay_set)
        if self._set_floor is not None and same_lineage:
            seq, raw = self._set_floor
            if a.relay_set["set_seq"] < seq or (a.relay_set["set_seq"] == seq and raw != set_bytes):
                raise DynError(D.REFUSED_PREDECESSOR, "RelaySet sequence regressed or forked")
        for row in a.relay_set["entries"]:
            previous = self._relay_floor.get(row["peer_id"]) if same_lineage else None
            if previous:
                _relay_successor(previous, row)

    def membership(self, workflow):
        """Compare head voters to durable Q state AND the real member API.

        Call only with a QuorumWorkflow backed by shard's MemberAPIProxy. The
        reader grants no right to mutate membership and never rewrites genesis.
        """
        from mesh.control.member_proxy import MemberAPIProxy
        if not isinstance(workflow.store, MemberAPIProxy):
            raise DynError(D.REFUSED_AUTH, "fenced member proxy required")
        a = self.read()
        if S.binding_of(workflow.binding) != S.binding_of(a.head):
            raise DynError(D.WRONG_RUN)
        cur, membership_row = workflow._membership()
        voters, learners, members, cluster = workflow.readback()
        vl = a.voter_list
        if (vl["cluster_id"] != workflow.cluster_id or vl["etcd_cluster_id"] != cluster
                or cur["etcd_cluster_id"] != cluster or cur["cluster_id"] != vl["cluster_id"]
                or cur["membership_revision"] != vl["membership_revision"]
                or voters != cur["voter_ids"] or learners != cur["learner_ids"]
                or set(voters) != {m["peer_id"] for m in vl["voters"]}
                or set(learners) != {m["peer_id"] for m in vl["learners"]}):
            raise DynError(D.REFUSED_PREDECESSOR, "live membership differs from current head")
        mapping = workflow.map_members(members)
        keys = [workflow.p.key("cluster/membership")] + [workflow.p.key("cluster/member-added/"+p.hex())
            for p in voters + learners]
        rows, _ = workflow.store.get_many(keys)
        if rows[keys[0]] != membership_row:
            raise DynError(D.REFUSED_PREDECESSOR, "membership changed during readback")
        for entry in vl["voters"] + vl["learners"]:
            peer = entry["peer_id"]
            ident = workflow.identities[peer]
            member = mapping[peer]
            added = rows[workflow.p.key("cluster/member-added/"+peer.hex())]
            if (entry["etcd_member_id"] != format(member.id, "x")
                    or added is None or cbor.decode(added.value) != entry["membership_revision"]
                    or entry["operator_id"] != ident.operator_id
                    or entry["role_cert_cid"] != ident.role_cert_cid
                    or canonical_endpoints(entry["endpoints"]) != canonical_endpoints(ident.endpoints)
                    or set(member.peer_urls) != set(ident.peer_urls)
                    or workflow.role_cert_live(ident.role_cert_cid, peer) is not True):
                raise DynError(D.CERT_INVALID, "live member differs from certified voter identity")
        if self.read().head_cid != a.head_cid:
            raise DynError(D.REFUSED_PREDECESSOR, "head changed during membership read")
        return vl
