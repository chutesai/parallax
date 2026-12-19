"""T-57 genesis local install (CONTRACTS.md A1 T-57, SP-14, B3.4, B3.4.4, B3.10.1).

One transaction family per destination partition. T-57.0 binds the partition to the
run: it compares that ``genesis``, ``lineage``, ``policy`` and ``route`` are all absent
and writes them with the bootstrap floors. T-57.1 installs bounded chunks of
partition-local rows; the last chunk marks the install COMPLETE. T-57.1 is not part of this
S1 package: plans with a genesis_digest are refused and land with the S3 owners of those rows. No training effect
can commit in a partition before its install is COMPLETE (effects compare L and Q,
which do not exist before T-57.0, and GENESIS->TRAINING is T-46.G).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Sequence

from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus

from . import schema as S
from . import txn as T
from .client import EtcdControlStore

EMPTY_ARRAY_CID = ids.cid(cbor.encode([]))
EMPTY_MAP_CID = ids.cid(cbor.encode({}))


@dataclass(frozen=True)
class GenesisPlan:
    """Verified inputs shared by every partition's install."""

    run_object_env: bytes
    run_object: dict
    route_spec: list[dict]
    binding: dict
    cluster_genesis: dict
    control_service_pubkey: bytes
    cluster_geneses: dict[int, dict] = field(default_factory=dict)
    cluster_map: dict | None = None

    @property
    def run_object_cid(self) -> bytes:
        return ids.cid(self.run_object_env)


CONTROL_SERVICE_CERT = S.Schema("control-service-cert", (
    S.F("v", S.UINT), S.F("serial", S.UINT), S.F("lineage_id", S.HEX32), S.F("subject_pubkey", S.BSTR, length=32),
    S.F("caps", S.ARRAY, elem=S.TSTR, order="set"), S.F("not_before_unix_ms", S.UNIX_MS),
    S.F("not_after_unix_ms", S.UNIX_MS)),
    validator=lambda c: None if c["serial"] >= 1 and c["not_before_unix_ms"] <= c["not_after_unix_ms"]
    and c["not_after_unix_ms"] - c["not_before_unix_ms"] <= 180 * 86_400_000
    else (_ for _ in ()).throw(T.Refuse(DynStatus.CERT_INVALID, "control-service cert serial/validity")))


def verify_bootstrap_authority(*, root_pubkey: bytes, cluster_genesis_env: bytes, control_service_cert_env: bytes,
                               now_ms: int) -> tuple[dict, bytes]:
    """T-57/SP-14 authority: root-signed ClusterGenesis naming a root-signed ControlServiceCert.

    Returns (cluster_genesis_body, control_service_pubkey). The RunObject must be signed by that key.
    """
    if not isinstance(root_pubkey, (bytes, bytearray)) or len(root_pubkey) != 32:
        raise T.Refuse(
            DynStatus.CERT_INVALID,
            "REFUSED_MISSING_PINNED_ROOT_KEY: pinned 32-byte root_pubkey is required to verify ClusterGenesis",
        )
    root_pubkey = bytes(root_pubkey)
    cg = S.CLUSTER_GENESIS.decode(envelope.verify("cluster-genesis", cluster_genesis_env, root_pubkey).body_bytes)
    try:
        cert = CONTROL_SERVICE_CERT.decode(
            envelope.verify("control-service-cert", control_service_cert_env, root_pubkey).body_bytes)
    except DynError as e:
        if e.status == DynStatus.BAD_SIGNATURE or e.status == DynStatus.CERT_INVALID:
            raise
        raise T.Refuse(DynStatus.CERT_INVALID, f"control-service cert schema: {e}") from None
    if ids.cid(control_service_cert_env) != cg["control_service_cert_cid"]:
        raise T.Refuse(DynStatus.CERT_INVALID, "ClusterGenesis does not name this control-service cert")
    if cert["lineage_id"] != cg["lineage_id"] or "sign-head" not in cert["caps"]:
        raise T.Refuse(DynStatus.CERT_INVALID, "control-service cert lineage/caps")
    if not (cert["not_before_unix_ms"] <= now_ms <= cert["not_after_unix_ms"]):
        raise T.Refuse(DynStatus.EXPIRED, "control-service cert outside its validity window")
    if not isinstance(cert["subject_pubkey"], bytes) or len(cert["subject_pubkey"]) != 32:
        raise T.Refuse(DynStatus.CERT_INVALID, "control-service subject key")
    return cg, cert["subject_pubkey"]


def verify_plan(run_object_env: bytes, route_spec: list[dict], *, root_pubkey: bytes, cluster_genesis_env: bytes,
                control_service_cert_env: bytes, now_ms: int, supported_run_versions=(1,),
                capability_limits: bytes | None = None, cluster_map: dict | None = None,
                cluster_geneses: bytes | None = None) -> GenesisPlan:
    """Verify bootstrap authority, the signed RunObject and its disjoint, complete route map (T-57.0)."""
    cg, control_service_pubkey = verify_bootstrap_authority(
        root_pubkey=root_pubkey, cluster_genesis_env=cluster_genesis_env,
        control_service_cert_env=control_service_cert_env, now_ms=now_ms)
    ver = envelope.verify("run-object", run_object_env, control_service_pubkey)
    ro = S.RUN_OBJECT.validate(ver.body) if ver.body.get("v") == 1 else S.RUN_OBJECTS.validate(ver.body)
    if ro["v"] not in supported_run_versions:
        raise T.Refuse(DynStatus.UNKNOWN_FIELD, "RunObject version is not supported at this boundary")
    S.supported_versions(supported_run_versions)
    roots = {}
    if ro["v"] == 2:
        if capability_limits is None or cluster_map is None:
            raise T.Refuse(DynStatus.MISSING_FIELD, "v2 needs capability_limits and cluster_map artifacts")
        S.validate_capability_limits(capability_limits, ro)
        mapping = verify_cluster_map(cluster_map, ro, route_spec)
        if (len(mapping["clusters"]) != 1 or "cluster_geneses_cid" in ro
                or any(e["partition"] != "0" for e in route_spec)):
            roots = verify_cluster_genesis_cover(ro, mapping, cluster_geneses, root_pubkey=root_pubkey)
        else:
            roots = {mapping["clusters"][0]["cluster_id"]: cg}
        if cg not in roots.values() or int(cg["etcd_cluster_id"], 16) not in roots:
            raise T.Refuse(DynStatus.REFUSED_BINDING, "cluster map differs from authenticated ClusterGenesis")
    if any(cg[k] != ro[k] for k in ("run_genesis_id", "run_id", "lineage_id")):
        raise T.Refuse(DynStatus.REFUSED_BINDING, "ClusterGenesis and RunObject name different runs/lineages")
    from mesh.control import production_policy as _PP
    try:
        _PP.enforce_genesis_run_mode_binding(cg, ro, where="genesis.verify_plan")
    except _PP.ProductionPolicyError as exc:
        raise T.Refuse(DynStatus.REFUSED_POLICY, str(exc)) from None
    from mesh.identity.bootstrap_contributors import check_commitment
    check_commitment(ro, cg)
    if "genesis_digest" in ro:
        # T-57.1 chunked installs (ownership/placement epoch-1 tables) land with the S3 packages that own
        # those rows; a Stage 1 S1 plan must be chunkless.
        raise T.Refuse(DynStatus.REFUSED_STATE, "chunked genesis (genesis_digest) is not supported by this install")
    verify_route_spec(ro, route_spec)
    binding = S.lineage_binding(ro["run_genesis_id"], ro["run_id"], ro["lineage_id"])
    lim = ro["limits"]
    try:
        T.seal_limits(ro["run_id"], max_txn_ops=lim["max_txn_ops"], replay_window_keys=ro["replay_window_keys"],
                      max_request_bytes=lim["max_request_bytes"], max_value_bytes=lim["max_value_bytes"],
                      retained_head_window=ro["retained_head_window"])
    except ValueError as exc:
        raise T.Refuse(DynStatus.REFUSED_POLICY, str(exc)) from None
    return GenesisPlan(run_object_env, ro, route_spec, binding, cg, control_service_pubkey, roots, cluster_map)


def verify_route_spec(ro, route_spec):
    """Validate the sealed W1 singleton cover; sharded installation is a later mount."""
    cid, digest = S.route_map_commitments(route_spec)
    if cid != ro["route_map_cid"] or digest != ro["route_map_digest"]:
        raise T.Refuse(DynStatus.REFUSED_BINDING, "route spec does not hash to the RunObject commitments")
    for e in route_spec:
        if not isinstance(e, dict) or set(e) != set(S.ROUTE_SPEC_FIELDS):
            raise T.Refuse(DynStatus.RECORD_REJECTED, "route spec element shape")
        S.ROUTE_RECORD.validate(dict(e, run_object_cid=ids.cid(b"")))
    cbor.check_iarray(route_spec, ("domain", "partition"))
    cover = cbor.sorted_iarray([{"domain": e["domain"], "partition": e["partition"], "ranges": e["ranges"]}
                                for e in route_spec], ("domain", "partition"))
    cover_digest = hashlib.sha256(cbor.encode(cover)).digest()
    seen: dict[str, set[int]] = {}
    covered_domains = set()
    for e in route_spec:
        if set(e) != set(S.ROUTE_SPEC_FIELDS) or e["route_generation"] != ro["route_generation"]:
            raise T.Refuse(DynStatus.REFUSED_BINDING, "route spec element shape/generation")
        S.ROUTE_RECORD.validate(dict(e, run_object_cid=ids.cid(b"")))  # field types (local-only cid stubbed)
        if e["complete_cover_digest"] != cover_digest:
            raise T.Refuse(DynStatus.REFUSED_DIGEST, "complete_cover_digest does not match the route map")
        if not e["ranges"]:
            raise T.Refuse(DynStatus.REFUSED_STATE, f"{e['domain']}/{e['partition']} has no ranges")
        rs = set(e["ranges"])
        prev = seen.setdefault(e["domain"], set())
        if prev & rs:
            raise T.Refuse(DynStatus.REFUSED_STATE, f"overlapping ranges in {e['domain']} (A0-02)")
        prev |= rs
        covered_domains.add(e["domain"])
    if covered_domains != set(S.DOMAINS):
        raise T.Refuse(DynStatus.REFUSED_STATE, "route map does not cover every domain")
    # Stage 1 (A0-02): exactly one partition "0" per domain, with ranges [0].
    if ro["v"] == 1 and (len(route_spec) != len(S.DOMAINS) or any(e["partition"] != "0" or e["ranges"] != [0] for e in route_spec)):
        raise T.Refuse(DynStatus.REFUSED_STATE, "Stage 1 route map must be one singleton partition 0 per domain")
    if ro["v"] == 2 and any([(e["partition"], e["ranges"]) for e in route_spec if e["domain"] == d] != [("0", [0])]
                            for d in ("members", "services", "relays")):
        raise T.Refuse(DynStatus.REFUSED_STATE, "control domains retain one authority at partition 0")
    # Stage 1: ownership/placement ranges must cover range index 0..max contiguously (B containment).
    for d, rs in seen.items():
        if rs != set(range(len(rs))):
            raise T.Refuse(DynStatus.REFUSED_STATE, f"{d} ranges are not a complete cover")
    owners = [e for e in route_spec if e['domain'] == 'ownership']
    if ro['v'] == 2 and (len(owners) > 1 or 'ownership_ranges' in ro):
        if 'ownership_ranges' not in ro:
            raise T.Refuse(DynStatus.MISSING_FIELD, 'sharded ownership needs a signed block/range table')
        if seen['ownership'] != {e['range'] for e in ro['ownership_ranges']}:
            raise T.Refuse(DynStatus.REFUSED_BINDING, 'ownership routes differ from the signed block/range table')


def verify_cluster_map(cluster_map, run_object, route_spec):
    """CID-bound immutable map and exact partition cover; no registry hint authority."""
    from .registry import CLUSTER_MAP
    record = CLUSTER_MAP.validate(cluster_map)
    raw = CLUSTER_MAP.encode(record)
    if (record["run_id"] != run_object["run_id"] or ids.cid(raw) != run_object["cluster_map_cid"]
            or ids.sha256(raw) != run_object["cluster_map_digest"] or record["generation"] != run_object["route_generation"]):
        raise T.Refuse(DynStatus.REFUSED_BINDING, "cluster map commitment/run mismatch")
    mapped = {(e["domain"], e["partition"]) for e in record["routes"]}
    if mapped != {(e["domain"], e["partition"]) for e in route_spec}:
        raise T.Refuse(DynStatus.REFUSED_BINDING, "cluster map does not exactly cover the sealed routes")
    return record


def verify_cluster_genesis_cover(ro, mapping, raw, *, root_pubkey):
    """Exact root-signed physical cluster cover, CID-pinned by the signed v2 plan."""
    if raw is None or "cluster_geneses_cid" not in ro:
        raise T.Refuse(DynStatus.MISSING_FIELD, "multi-cluster plan needs cluster_geneses_cid and bytes")
    if ids.cid(raw) != ro["cluster_geneses_cid"]:
        raise T.Refuse(DynStatus.REFUSED_DIGEST, "cluster genesis cover CID differs")
    cover = S.CLUSTER_GENESIS_COVER.decode(raw)
    expected = {e["cluster_id"] for e in mapping["clusters"]}
    if {e["cluster_id"] for e in cover["entries"]} != expected:
        raise T.Refuse(DynStatus.REFUSED_BINDING, "cluster genesis cover is incomplete")
    result = {}
    for entry in cover["entries"]:
        signed = entry["genesis_env"]
        cg = S.CLUSTER_GENESIS.decode(envelope.verify("cluster-genesis", signed, root_pubkey).body_bytes)
        if (S.binding_of(cg) != S.binding_of(ro) or cg["etcd_cluster_id"] != format(entry["cluster_id"], "x")
                or ids.cid(signed) != entry["genesis_cid"] or ids.sha256(signed) != entry["genesis_digest"]):
            raise T.Refuse(DynStatus.REFUSED_BINDING, "cluster genesis run/cluster/digest differs")
        result[entry["cluster_id"]] = cg
    if (len({cg["cluster_id"] for cg in result.values()}) != len(result)
            or len({cg["control_service_cert_cid"] for cg in result.values()}) != 1):
        raise T.Refuse(DynStatus.REFUSED_BINDING, "duplicate logical ClusterGenesis identity")
    return result


def initial_policy(plan: GenesisPlan) -> dict:
    ro = plan.run_object
    enablement = cbor.sorted_iarray([{"domain": e["domain"], "partition": e["partition"], "enabled": e["enabled"]}
                                     for e in plan.route_spec], ("domain", "partition"))
    body_digest = hashlib.sha256(envelope.open_envelope(plan.run_object_env)["body"]).digest()
    from mesh.control import learner_tier as _LT
    from mesh.control.open_admission import allow_zero_learners as _open_zero
    _tier_has_founders = (
        _LT.is_enabled(ro)
        and isinstance(ro.get("native_initialization"), dict)
        and bool(ro["native_initialization"].get("owners"))
    )
    initial_status = "TRAINING" if (_open_zero(ro) and not _tier_has_founders) else "OPENING"
    policy = {
        "v": 1, "policy_seq": 1, "source_revision": 0, "run_object_cid": plan.run_object_cid,
        "run_object_digest": body_digest, "run_status": initial_status,
        "protocol_version_min": ro["protocol_version_min"], "protocol_version_max": ro["protocol_version_max"],
        "packages": ro["packages"], "packages_revoked": [], "admission_policy": ro["admission_policy"],
        "owner_policy": ro["owner_policy"], "capability_limits": EMPTY_MAP_CID, "rate_limits": EMPTY_MAP_CID,
        "partition_enablement": ids.cid(cbor.encode(enablement)), "source_policy_cid": plan.run_object_cid,
        "source_policy_digest": body_digest, "valid_from_tokens": 0, "rank_count": ro["rank_count"],
        "orders_cid": EMPTY_ARRAY_CID, "controls_cid": EMPTY_ARRAY_CID, "term": 1}
    if ro["v"] == 2:
        policy.update(v=2, **S.binding_of(ro), run_object_version=2,
                      capability_limits=ro["capability_limits"], rate_limits=ro["rate_limits"])
        policy.update({k: ro[k] for k in S.V2_POLICY_INPUTS if k in ro})
    return S.POLICY_COPIES.validate(policy)


def _route_row(plan: GenesisPlan, p: S.Partition) -> dict:
    for e in plan.route_spec:
        if e["domain"] == p.domain and e["partition"] == p.partition:
            return S.ROUTE_RECORD.validate(dict(e, run_object_cid=plan.run_object_cid))
    raise T.Refuse(DynStatus.REFUSED_STATE, f"partition {p.label} is not in the route map")


RESERVED_TOP = ("genesis", "lineage", "policy", "route", "op", "svc", "sess", "auth", "run", "heads", "replay")


def install_base(store: EtcdControlStore, p: S.Partition, plan: GenesisPlan, *,
                 bootstrap_rows: Sequence[tuple[str, bytes]] = ()) -> T.Outcome:
    """``bootstrap_rows``: owner-supplied, already schema-validated create-only rows of this partition
    (e.g. members/0 ``composer/next`` and ``descriptor-floor`` from package A2) installed atomically."""
    """T-57.0: bind one partition (genesis PENDING/COMPLETE, lineage, policy, route, bootstrap floors)."""
    if p.run_id != plan.binding["run_id"]:
        return T.Outcome(DynStatus.REFUSED_BINDING, detail="partition run_id differs from the RunObject")
    ro = plan.run_object
    if ro["v"] == 2:
        # GenesisPlan contains caller-visible maps: recheck their signed CID
        # before using a route to select a physical destination.
        if plan.cluster_map is None:
            return T.Outcome(DynStatus.MISSING_FIELD, detail="v2 plan lacks authenticated cluster map")
        verify_cluster_map(plan.cluster_map, ro, plan.route_spec)
        # Bind the physical destination before any bootstrap mutation.
        store.revision()
        home = next((r["cluster_id"] for r in (plan.cluster_map or {}).get("routes", [])
                     if (r["domain"], r["partition"]) == (p.domain, p.partition)),
                    int(plan.cluster_genesis["etcd_cluster_id"], 16))
        cg = plan.cluster_geneses.get(home, plan.cluster_genesis)
        if store.cluster_id != home or format(store.cluster_id, "x") != cg["etcd_cluster_id"]:
            return T.Outcome(DynStatus.REFUSED_BINDING, detail="genesis destination cluster mismatch")
        S.validate_policy_binding(initial_policy(plan), ro, plan.run_object_env)
        verify_route_spec(ro, plan.route_spec)
    q = T.q_key("genesis", ro["run_genesis_id"], p.domain, p.partition, 0)
    route = _route_row(plan, p)
    policy = initial_policy(plan)
    genesis = S.GENESIS_INSTALL.validate({
        "v": 1, **S.binding_of(plan.binding), "run_object_cid": plan.run_object_cid,
        "route_generation": ro["route_generation"], "state": "COMPLETE",
        "chunk_count": 0, "next_chunk": 0, "term": 1})
    for k, v in bootstrap_rows:
        if k.split("/", 1)[0] in RESERVED_TOP:
            raise T.Refuse(DynStatus.REFUSED_STATE, f"bootstrap row {k} uses a reserved key")
        from mesh.wire import cbor as _c
        _c.check(v)
    phash = T.payload_hash({"genesis": genesis, "route": route, "policy": policy, "partition": p.label,
                            "rows": [{"k": k, "cid": ids.cid(v)} for k, v in bootstrap_rows]})

    def build(r: T.Reads) -> T.Txn:
        tx = T.Txn(p)
        for k in ("genesis", "lineage", "policy", "route"):
            if r.get(k) is not None:
                raise T.Refuse(DynStatus.REFUSED_STATE, f"{k} already installed")
            tx.absent(k)
        tx.put("genesis", S.GENESIS_INSTALL.encode(genesis))
        tx.put("lineage", S.LINEAGE_BINDING.encode(plan.binding))
        tx.put("policy", S.POLICY_COPIES.encode(policy))
        tx.put("route", S.ROUTE_RECORD.encode(route))
        if p.domain == "services":
            body = envelope.open_envelope(plan.run_object_env)["body"]
            tx.absent("run/object")
            tx.put("run/object", S.RUN_OBJECT_POINTER.encode({
                "v": 1, "term": 1, "record_cid": plan.run_object_cid,
                "record_digest": hashlib.sha256(body).digest()}))
            win = ro["retained_head_window"]
            tx.absent("heads/floor")
            tx.put("heads/floor", S.HEADS_FLOOR.encode({
                "v": 1, "term": 1, "seq": 1, "retained_window": win,
                "closure_digest": hashlib.sha256(cbor.encode([])).digest()}))
            tx.absent("heads/window")
            tx.put("heads/window", S.HEADS_WINDOW.encode({"v": 1, "term": 1, "occupancy": 0, "retained_window": win}))
        for k, v in bootstrap_rows:
            tx.absent(k)
            tx.put(k, v)
        tx.charge_replay("genesis", r.get("replay/index/genesis"), live_window=ro["replay_window_keys"],
                         source_lineage=plan.binding["lineage_id"])
        tx.receipt(q, phash, "OK", plan.binding)
        return tx

    if _over_op_cap(build, p):
        # The whole install does not fit the sealed operation cap of one transaction (many grant
        # shards): staged chunks under a PENDING genesis row, then one final transaction that is
        # the commit marker. An install that fits takes the single transaction below, as always.
        return _install_split(store, p, plan, q=q, phash=phash, genesis=genesis, policy=policy, route=route,
                              bootstrap_rows=list(bootstrap_rows))
    return T.commit(store, p, q=q, phash=phash,
                    read_suffixes=["genesis", "lineage", "policy", "route", "run/object", "heads/floor", "heads/window",
                                   "replay/index/genesis", *[k for k, _ in bootstrap_rows]],
                    build=build,
                    classify=lambda r: DynStatus.REFUSED_STATE if r.get("genesis") is not None else None)


def _over_op_cap(build, p: S.Partition) -> bool:
    """True when the single install transaction, built against an empty partition, needs more
    operations than one transaction may carry. Pure: nothing is read from or sent to the store."""
    try:
        trial = build(T.Reads(p, 0, {}))
    except (T.Refuse, DynError):
        return False   # the single transaction path reports the refusal exactly as before
    return trial.op_count > trial.max_ops


def split_chunks(p: S.Partition, bootstrap_rows: Sequence[tuple[str, bytes]]) -> list[list[tuple[str, bytes]]]:
    """Deterministic chunks of the bootstrap rows, each small enough for one staging transaction
    (two compares and one write for the genesis row, one compare and one write per row; at most
    half of the sealed request bytes). Every installer of the same plan derives the same chunks."""
    max_ops = T.Txn(p).max_ops
    per_chunk = max(1, (max_ops - 3) // 2)
    byte_cap = T.request_cap(p.run_id) // 2
    chunks: list[list[tuple[str, bytes]]] = []
    cur: list[tuple[str, bytes]] = []
    size = 0
    for k, v in bootstrap_rows:
        cost = 2 * len(p.key(k).encode()) + len(v) + 32
        if cur and (len(cur) >= per_chunk or size + cost > byte_cap):
            chunks.append(cur)
            cur, size = [], 0
        cur.append((k, bytes(v)))
        size += cost
    if cur:
        chunks.append(cur)
    return chunks


SPLIT_ATTEMPTS = 64


def _install_split(store: EtcdControlStore, p: S.Partition, plan: GenesisPlan, *, q: str, phash: bytes,
                   genesis: dict, policy: dict, route: dict,
                   bootstrap_rows: list[tuple[str, bytes]]) -> T.Outcome:
    """Install one partition in several transactions with an atomic final commit.

    Staging transaction i compares the genesis row (absent for i = 0, else the exact PENDING row
    with ``next_chunk == i``), compares every row of chunk i absent, writes them and advances the
    PENDING row. Only bootstrap rows and the PENDING genesis row exist while staging: ``lineage``,
    ``policy``, ``route``, the services pointers and the operation receipt are written by the final
    transaction together with ``state = COMPLETE``, so every reader that requires a COMPLETE
    genesis, a lineage, a policy, a route or the genesis receipt sees nothing before the final
    commit and everything after it. A later or concurrent installer resumes at the stored
    ``next_chunk`` after checking that the rows already staged are byte-equal to its own plan.
    """
    ro = plan.run_object
    chunks = split_chunks(p, bootstrap_rows)
    n = len(chunks)
    op_suffix = S.rest("op", q)
    base = {k: genesis[k] for k in genesis if k not in ("state", "chunk_count", "next_chunk", "term")}

    def pending(i: int) -> bytes:
        return S.GENESIS_INSTALL.encode(S.GENESIS_INSTALL.validate(
            dict(base, state="PENDING", chunk_count=n, next_chunk=i, term=i + 1)))

    def final_build(r: T.Reads) -> T.Txn:
        g = r.get("genesis")
        if g is None or g.value != pending(n):
            raise T.Refuse(DynStatus.REFUSED_STATE, "genesis is not at the last staged chunk of this plan")
        tx = T.Txn(p)
        tx.row("genesis", g)
        for k in ("lineage", "policy", "route"):
            if r.get(k) is not None:
                raise T.Refuse(DynStatus.REFUSED_STATE, f"{k} already installed")
            tx.absent(k)
        tx.put("genesis", S.GENESIS_INSTALL.encode(S.GENESIS_INSTALL.validate(
            dict(base, state="COMPLETE", chunk_count=n, next_chunk=n, term=n + 2))))
        tx.put("lineage", S.LINEAGE_BINDING.encode(plan.binding))
        tx.put("policy", S.POLICY_COPIES.encode(policy))
        tx.put("route", S.ROUTE_RECORD.encode(route))
        if p.domain == "services":
            body = envelope.open_envelope(plan.run_object_env)["body"]
            tx.absent("run/object")
            tx.put("run/object", S.RUN_OBJECT_POINTER.encode({
                "v": 1, "term": 1, "record_cid": plan.run_object_cid,
                "record_digest": hashlib.sha256(body).digest()}))
            win = ro["retained_head_window"]
            tx.absent("heads/floor")
            tx.put("heads/floor", S.HEADS_FLOOR.encode({
                "v": 1, "term": 1, "seq": 1, "retained_window": win,
                "closure_digest": hashlib.sha256(cbor.encode([])).digest()}))
            tx.absent("heads/window")
            tx.put("heads/window", S.HEADS_WINDOW.encode({"v": 1, "term": 1, "occupancy": 0, "retained_window": win}))
        tx.charge_replay("genesis", r.get("replay/index/genesis"), live_window=ro["replay_window_keys"],
                         source_lineage=plan.binding["lineage_id"])
        tx.receipt(q, phash, "OK", plan.binding, extra_affected=[k for k, _ in bootstrap_rows])
        return tx

    def final_classify(r: T.Reads):
        g = r.get("genesis")
        return DynStatus.REFUSED_STATE if g is not None and g.value != pending(n) else None

    last = ""
    for _ in range(SPLIT_ATTEMPTS):
        try:
            reads = T.read(store, p, [op_suffix, "genesis"])
            rec = reads.get(op_suffix) or T.archived_receipt(store, p, q, reads.revision)
        except T.Compacted:
            last = "archive lookup raced compaction"
            continue
        except (T.StoreUnavailable, T.StoreError, DynError) as exc:
            return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))
        if rec is not None:
            return T._receipt_outcome(rec, phash, reads.revision)
        g = reads.get("genesis")
        if g is None:
            i = 0
        else:
            cur = S.GENESIS_INSTALL.decode(g.value)
            i = cur["next_chunk"]
            if cur["state"] != "PENDING" or i > n or g.value != pending(i):
                return T.Outcome(DynStatus.REFUSED_STATE, reads.revision,
                                 detail="genesis row is not a staged install of this plan")
        # Rows a previous installer staged must be exactly this plan's rows.
        staged = [kv for chunk in chunks[:i] for kv in chunk]
        try:
            have = T.read(store, p, [k for k, _ in staged]) if staged else None
        except T.StoreUnavailable as exc:
            return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))
        for k, v in staged:
            row = have.get(k)
            if row is None or row.value != v:
                return T.Outcome(DynStatus.REFUSED_STATE, reads.revision,
                                 detail=f"staged genesis row {k} differs from this plan")
        if i == n:
            return T.commit(store, p, q=q, phash=phash,
                            read_suffixes=["genesis", "lineage", "policy", "route", "run/object", "heads/floor",
                                           "heads/window", "replay/index/genesis"],
                            build=final_build, classify=final_classify)
        tx = T.Txn(p)
        tx.row("genesis", g)
        for k, v in chunks[i]:
            tx.absent(k)
            tx.put(k, v)
        tx.put("genesis", pending(i + 1))
        tx.check_budget()
        try:
            res = store.txn(tx.compares, tx.success)
        except T.StoreUnavailable as exc:
            return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))
        except T.StoreError as exc:
            st = {3: DynStatus.REFUSED_LIMIT, 5: DynStatus.REFUSED_STATE}.get(exc.code, DynStatus.RETRY_UNAVAILABLE)
            return T.Outcome(st, detail=str(exc))
        except T.AmbiguousCommit:
            last = "ambiguous staging commit; re-read"
            continue
        if res.succeeded:
            continue
        # Lost a race with another installer (the genesis row moved: re-read and resume), or a row
        # of this chunk exists outside any staged install, which no installer may overwrite.
        try:
            after = T.read(store, p, ["genesis", *[k for k, _ in chunks[i]]])
        except T.StoreUnavailable as exc:
            return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=str(exc))
        ag = after.get("genesis")
        if (ag.value if ag is not None else None) == (g.value if g is not None else None):
            taken = [k for k, _ in chunks[i] if after.get(k) is not None]
            if taken:
                return T.Outcome(DynStatus.REFUSED_STATE, after.revision,
                                 detail=f"row {taken[0]} exists outside the staged genesis install")
        last = "another installer advanced the staged genesis; resumed"
    return T.Outcome(DynStatus.RETRY_UNAVAILABLE, detail=f"staged genesis install did not finish: {last}")


def install_all(store: EtcdControlStore, plan: GenesisPlan, *,
                bootstrap_rows: dict[str, Sequence[tuple[str, bytes]]] | None = None) -> dict[str, T.Outcome]:
    """Install every Stage 1 singleton partition (chunkless). Idempotent: reruns return SUCCESS_EQUIVALENT."""
    out = {}
    rows = bootstrap_rows or {}
    for route in plan.route_spec:
        p = S.Partition(plan.binding["run_id"], route["domain"], route["partition"])
        destination = store.for_partition(p) if hasattr(store, "for_partition") else store
        out[p.label] = install_base(destination, p, plan, bootstrap_rows=rows.get(p.label, ()))
    return out


def genesis_complete(store: EtcdControlStore, p: S.Partition) -> bool:
    row, _ = store.get(p.key("genesis"))
    return row is not None and S.GENESIS_INSTALL.decode(row.value)["state"] == "COMPLETE"
