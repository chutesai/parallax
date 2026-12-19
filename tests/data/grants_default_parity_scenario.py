"""A fixed grant-path scenario on the DEFAULT path, replayable at any commit.

Default path: one grant shard, a run object with none of the newer switches (no open admission,
no learner tier, no sealed grant runtime parameters), member-authenticated learners. The
scenario drives the data authority and the relay's DynGrant handlers through issue, replay,
completion, payload fork, terminal completion, retention maintenance, settlement of a fenced
member, re-grant of reclaimed blocks, a corrupt-block report and the aggregate clock, with a
fixed clock, fixed keys and a deterministic in-memory control store.

After every step it records the answer and a digest of every row in the store. Run at commit
589306942 it produced ``golden/grants_default_path_589306942.json``; the parity test replays it
on the current tree and requires the same answers and the same stored bytes at every step.

The module uses only interfaces that exist at 589306942, so the same file runs on both trees:

    python -m tests.data.grants_default_parity_scenario <work dir> <out.json>
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

from mesh.control import members as M, schema as S, txn as T
from mesh.control.client import Delete, Get, Put, Row, TxnResult
from mesh.data import grants as G
from mesh.data.canon_authority_state import CanonManifestStore
from mesh.data.canon_schedule import build_stage_manifest
from mesh.data.canon_trust import sign_canon_manifest, sign_mix_weights
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

BASE_COMMIT = "589306942c5679429feef6ed209d2afa6b27a06a"
NOW_MS = 1_800_000_000_000
BLOCK_TOKENS = 8192


class DeterministicStore:
    """In-memory control store with the client's read and transaction semantics."""

    def __init__(self):
        self.rev = 1
        self.rows: dict[str, Row] = {}
        self._lease = 7000

    # -- reads ---------------------------------------------------------------
    def revision(self) -> int:
        return self.rev

    def get(self, key, *, revision=0):
        return self.rows.get(key), self.rev

    def get_many(self, keys, *, revision=0):
        return {k: self.rows.get(k) for k in keys}, self.rev

    def _span(self, start, end):
        s = start if isinstance(start, str) else bytes(start).decode()
        e = end if isinstance(end, str) else bytes(end).decode("latin-1")
        return [row for key, row in sorted(self.rows.items()) if key >= s and key.encode("latin-1", "replace") < e.encode("latin-1", "replace")]

    def range(self, key, range_end=None, *, revision=0, limit=0, serializable=False, keys_only=False,
              count_only=False, min_mod_revision=0):
        if range_end is None:
            found = [self.rows[key]] if key in self.rows else []
        else:
            found = self._span(key, range_end)
        if min_mod_revision:
            found = [r for r in found if r.mod_revision >= min_mod_revision]
        count = len(found)
        more = bool(limit) and count > limit
        if limit:
            found = found[:limit]
        return ([] if count_only else found), self.rev, more, count

    def range_bounded(self, start, end, *, revision=0, page=500, keys_only=False, min_mod_revision=0):
        found = self._span(start, end)
        if min_mod_revision:
            found = [r for r in found if r.mod_revision >= min_mod_revision]
        return found, self.rev

    def range_prefix(self, prefix, *, revision=0, page=500, keys_only=False, min_mod_revision=0, limit=0):
        found = [row for key, row in sorted(self.rows.items()) if key.startswith(prefix)]
        if min_mod_revision:
            found = [r for r in found if r.mod_revision >= min_mod_revision]
        if limit:
            found = found[:limit]
        return found, self.rev

    def prefix_key_revisions(self, prefixes, *, revision, page, **_kw):
        return {p: [(r.key, r.mod_revision) for r in self.range_prefix(p)[0]] for p in prefixes}

    # -- writes --------------------------------------------------------------
    def put(self, key, value, lease=0):
        self.rev += 1
        prev = self.rows.get(key)
        self.rows[key] = Row(key, bytes(value), prev.create_revision if prev else self.rev, self.rev,
                             (prev.version + 1) if prev else 1, lease)

    def txn(self, compares, success, failure=()):
        ok = True
        for cmp in compares:
            row = self.rows.get(cmp.key)
            target = cmp.target.upper()
            actual = {
                "CREATE": 0 if row is None else row.create_revision,
                "MOD": 0 if row is None else row.mod_revision,
                "VERSION": 0 if row is None else row.version,
                "VALUE": b"" if row is None else row.value,
                "LEASE": 0 if row is None else row.lease,
            }[target]
            if (cmp.result == "EQUAL") != (actual == cmp.value):
                ok = False
                break
        ops = success if ok else failure
        responses = []
        mutated = any(isinstance(op, (Put, Delete)) for op in ops)
        if mutated:
            self.rev += 1
        for op in ops:
            if isinstance(op, Put):
                prev = self.rows.get(op.key)
                self.rows[op.key] = Row(op.key, bytes(op.value), prev.create_revision if prev else self.rev,
                                        self.rev, (prev.version + 1) if prev else 1, op.lease)
                responses.append(None)
            elif isinstance(op, Delete):
                self.rows.pop(op.key, None)
                responses.append(None)
            elif isinstance(op, Get):
                row = self.rows.get(op.key)
                responses.append([row] if row is not None else [])
        return TxnResult(ok, self.rev, tuple(responses))

    def lease_grant(self, ttl_s):
        self._lease += 1
        return self._lease, int(ttl_s)

    @contextmanager
    def request_deadline(self, deadline):
        yield

    @contextmanager
    def request_cancellation(self, cancelled):
        yield

    def cancel_requests(self, thread_id):
        return None

    def digest(self) -> tuple[str, int]:
        h = hashlib.sha256()
        for key, row in sorted(self.rows.items()):
            h.update(cbor.encode([key, row.value, int(row.lease)]))
        return h.hexdigest(), len(self.rows)

    def dump(self) -> dict:
        return {key: [row.value.hex(), int(row.lease)] for key, row in sorted(self.rows.items())}


def _jsonable(value):
    if isinstance(value, (bytes, bytearray)):
        return {"hex": bytes(value).hex()}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, D):
        return value.name
    return value


def _world(work: Path):
    from tests.data.test_canon_dataserve import _make_v1_canon_run_object, _make_val_artifact, _write_synthetic_member

    canon_root, val_dir, cidx_dir = work / "canon", work / "val", work / "cidx"
    _write_synthetic_member(canon_root, "m0", n_blocks=48, tokens_per_block=BLOCK_TOKENS, lane="web", domain="web", seed_offset=1)
    _write_synthetic_member(canon_root, "m1", n_blocks=48, tokens_per_block=BLOCK_TOKENS, lane="code", domain="code", seed_offset=2)
    val_c = {"val_s1": _make_val_artifact(val_dir, "val_s1", n_windows=2)}
    ctrl_seed = bytes(range(32))
    ctrl_pub = envelope.pubkey_of_seed(ctrl_seed)
    binding = {"run_genesis_id": "11" * 16, "run_id": "22" * 16, "lineage_id": "33" * 16}
    stage_tokens = 96 * BLOCK_TOKENS
    mix_env = sign_mix_weights({"m0": 0.5, "m1": 0.5}, binding=binding, stage="S1", stage_tokens=stage_tokens, seed=ctrl_seed)
    manifest = build_stage_manifest(
        canon_root, stage="S1", target_stage_tokens=stage_tokens, val_contracts=val_c, seal_block_merkle=True,
        merkle_cache_dir=cidx_dir, allow_planned_late_reservation=False, signed_mix_weights_env=mix_env,
        control_pubkey=ctrl_pub, expected_binding=binding,
    )
    signed_env = sign_canon_manifest(manifest, binding=binding, seed=ctrl_seed)
    ro = _make_v1_canon_run_object(binding, ctrl_pub, signed_env, manifest, urls=["https://127.0.0.1:9601"],
                                   tls_sha256=b"\x01" * 32, blocks_per_grant=2)
    ro["lead_fleet_tokens"] = 12 * BLOCK_TOKENS
    ro["lead_young_tokens"] = 12 * BLOCK_TOKENS
    ro["lead_young_inc_tokens"] = 12 * BLOCK_TOKENS
    mstore = CanonManifestStore(signed_env, ctrl_pub, ro, canon_root=canon_root, cidx_cache_dir=cidx_dir)
    return ro, binding, ctrl_seed, mstore


def _seed(store: DeterministicStore, ro, binding, ctrl_seed, mstore, members):
    p = S.Partition(ro["run_id"], "grants")
    ro_env = envelope.sign("run-object", ro, ctrl_seed)
    zero = ids.cid(b"")
    policy = {
        "v": 1, "policy_seq": 1, "source_revision": 1, "run_object_cid": ids.cid(ro_env),
        "run_object_digest": ids.sha256(ro_env), "run_status": "TRAINING",
        "protocol_version_min": ro["protocol_version_min"], "protocol_version_max": ro["protocol_version_max"],
        "packages": ro["packages"], "packages_revoked": [], "admission_policy": ro["admission_policy"],
        "owner_policy": ro["owner_policy"], "capability_limits": zero, "rate_limits": zero,
        "partition_enablement": zero, "source_policy_cid": ids.cid(ro_env),
        "source_policy_digest": ids.sha256(ro_env), "valid_from_tokens": 0, "rank_count": ro["rank_count"],
        "orders_cid": zero, "controls_cid": zero, "term": 1,
    }
    route = {"v": 1, "route_generation": 1, "domain": "grants", "partition": "0", "ranges": [0, 1],
             "complete_cover_digest": b"\x00" * 32, "run_object_cid": ids.cid(ro_env), "enabled": True, "term": 1}
    store.put(p.key("lineage"), S.LINEAGE_BINDING.encode(dict(v=1, **binding)))
    store.put(p.key("policy"), S.POLICY_COPY.encode(policy))
    store.put(p.key("route"), S.ROUTE_RECORD.encode(route))
    for suffix, value in G.genesis_rows(ro, mstore):
        store.put(p.key(suffix), value)
    for idx, pid in enumerate(members, start=1):
        lease = 500 + idx
        pterm = {"v": 1, "participant_id": pid, "incarnation": 1, "participant_term": 1, "term": 1,
                 "status": "live", "source_generation": 1, "source_revision": 1, "source_digest": b"\x00" * 32,
                 "role": "trainer", "effect_scope": "participant"}
        store.put(p.key(S.rest("auth", pid, 1)), M.AUTH_KEY.encode(
            {"v": 1, "participant_id": pid, "incarnation": 1, "participant_term": 1, "lease_id": str(lease),
             "source_rev": 1}), lease=lease)
        store.put(p.key(S.rest("pterm", pid)), M.PARTICIPANT_TERM.encode(pterm))
        store.put(p.key(S.rest("age-copy", pid, 1)), G.AGE.encode(
            {"v": 1, "term": 1, "participant_id": pid, "incarnation": 1, "admitted_unix_ms": NOW_MS - 3_600_000,
             "age_policy_digest": G.age_policy_digest(ro), "source_term": 1}))
    guards = {}
    for service, lease in (("data", 9001), ("retention", 9002)):
        suffix = S.svc_key(service, p)
        record = S.LEADER_RECORD.encode({
            "v": 1, "service": service, "partition": "0", "principal_peer_id": b"relay-0-fixed-id",
            "election_generation": 1, "lease_id": str(lease), "certificate_digest": b"\x00" * 32, "term": 1})
        store.put(p.key(suffix), record, lease=lease)
        row, _ = store.get(p.key(suffix))
        guards[service] = T.ElectionGuard(suffix=suffix, leader_revision=row.mod_revision, value=record, lease_id=lease)
    return p, guards


def _handlers(auth, ro):
    """Register the relay's DynGrant handlers for a relay that leads the data service."""
    from mesh.runtime.backbone.dyn_handlers import g

    handlers, starts, stops = {}, [], []
    service = SimpleNamespace(authority=auth, ro=ro)
    context = SimpleNamespace(ro=ro, data_service=service, data_authority=None, relay_runtime=None)
    dispatcher = SimpleNamespace(
        register_lifecycle=lambda start, stop: (starts.append(start), stops.append(stop)),
        register_handler=lambda _svc, method, handler, **_kw: handlers.__setitem__(method, handler),
    )
    g.register(dispatcher, context)
    for start in starts:
        start()
    return handlers, context, stops


def run_scenario(work: Path, *, dumps: dict | None = None) -> list[dict]:
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    ro, binding, ctrl_seed, mstore = _world(work)
    members = [hashlib.sha256(f"parity-member-{i}".encode()).hexdigest() for i in range(4)]
    store = DeterministicStore()
    p, guards = _seed(store, ro, binding, ctrl_seed, mstore, members)
    clock = [NOW_MS]
    auth = G.DataAuthority(store, p, dict(v=1, **binding), guards["data"], ro, mstore,
                           throughput=lambda _pid, _inc: BLOCK_TOKENS, clock=lambda: clock[0],
                           retention_guard=guards["retention"], supported_run_versions=(1,))
    trace: list[dict] = []

    def record(step: str, result=None, **extra):
        digest, n_keys = store.digest()
        entry = {"step": step, "state": digest, "keys": n_keys}
        if result is not None:
            status = getattr(result, "status", None)
            entry["status"] = D(status).name if status is not None else None
            for field in ("body", "range", "result"):
                value = getattr(result, field, None)
                if value not in (None, "", {}, b""):
                    entry[field] = _jsonable(value)
            for field in ("retry_after_ms",):
                if hasattr(result, field):
                    entry[field] = int(getattr(result, field))
        entry.update({k: _jsonable(v) for k, v in extra.items()})
        trace.append(entry)
        if dumps is not None:
            dumps[step] = store.dump()
        return result

    def safely(fn):
        try:
            return fn()
        except DynError as exc:
            return SimpleNamespace(status=exc.status)
        except T.Refuse as exc:
            return SimpleNamespace(status=exc.status)

    def body_of(rid, part, tokens):
        body = {"range_id": rid, "part": part, "tokens": tokens}
        body["payload_hash"] = T.payload_hash(body)
        return body

    def parts_of(res):
        return [int(x["tokens"]) for x in auth.manifest.parts(res.range["visit_interval"])]

    m0, m1, m2, m3 = members
    record("genesis", run_object=hashlib.sha256(S.RUN_OBJECTS.encode(ro)).hexdigest())

    # Issue, replay and refusals.
    g0 = record("issue m0 seq0", auth.issue(m0, 1, 0))
    g1 = record("issue m1 seq0", auth.issue(m1, 1, 0))
    g2 = record("issue m2 seq0", auth.issue(m2, 1, 0))
    g0b = record("issue m0 seq1", auth.issue(m0, 1, 1))
    record("issue m0 seq0 replay", auth.issue(m0, 1, 0))
    record("issue m0 seq3 gap", auth.issue(m0, 1, 3))
    record("issue m0 wrong incarnation", auth.issue(m0, 2, 0))
    record("issue unknown member", auth.issue("ff" * 32, 1, 0))
    record("counters after issues", counters=G.COUNTERS.decode(store.get(p.key("counters"))[0].value))

    # Completion: single part, replay, fork, wrong owner, the rest in one call, replay after close.
    t0 = parts_of(g0)
    rid0 = g0.body["range_id"]
    record("complete m0 r0 p0", auth.complete(m0, 1, body_of(rid0, 0, t0[0])))
    record("complete m0 r0 p0 replay", auth.complete(m0, 1, body_of(rid0, 0, t0[0])))
    record("complete m0 r0 p0 fork", auth.complete(m0, 1, body_of(rid0, 0, t0[0] + 1)))
    record("complete m1 on m0 range", auth.complete(m1, 1, body_of(rid0, 1, t0[1])))
    many = auth.complete_many(m0, 1, [body_of(rid0, i, t0[i]) for i in range(1, len(t0))])
    for i, res in enumerate(many):
        record(f"complete_many m0 r0 #{i}", res)
    record("complete m0 r0 p1 replay after close", auth.complete(m0, 1, body_of(rid0, 1, t0[1])))
    t1 = parts_of(g1)
    rid1 = g1.body["range_id"]
    for i, res in enumerate(auth.complete_many(m1, 1, [body_of(rid1, i, t1[i]) for i in range(len(t1))])):
        record(f"complete_many m1 r1 #{i}", res)

    # Retention maintenance (archival of terminal work), twice, then the aggregate clock.
    # The order in which maintenance archives terminal grants and how often it runs retention
    # housekeeping are part of the behaviour: log both.
    calls: list = []
    real_archive_terminal, real_retention = auth.archive_terminal, auth._maintain_retention

    def archive_terminal(pid, inc, request_seq):
        calls.append(["archive", members.index(pid), request_seq])
        return real_archive_terminal(pid, inc, request_seq)

    def maintain_retention(*args, **kwargs):
        calls.append(["retention"])
        return real_retention(*args, **kwargs)

    auth.archive_terminal, auth._maintain_retention = archive_terminal, maintain_retention

    def pending_view():
        return [[members.index(key.split("/")[-2]), len(queue)] for key, queue in auth._maintenance_pending]

    def maintain(step):
        clock[0] += 5_000
        del calls[:]
        outs = auth.maintain(drain_s=5.0)
        record(step, outcomes=[[D(o.status).name, o.result] for o in outs], calls=list(calls), pending=pending_view())

    def issue_and_complete(pid, seq, step):
        res = record(f"{step}: issue", auth.issue(pid, 1, seq))
        if res.ok:
            tokens = parts_of(res)
            done = auth.complete_many(pid, 1, [body_of(res.body["range_id"], i, t) for i, t in enumerate(tokens)])
            record(f"{step}: complete", done[-1], statuses=[D(x.status).name for x in done])
        return res

    for n in range(3):
        maintain(f"maintain #{n}")
    record("aggregate", safely(auth.aggregate))
    record("issue m0 seq0 replay after archival", auth.issue(m0, 1, 0))
    record("complete m0 r0 p0 replay after archival", auth.complete(m0, 1, body_of(rid0, 0, t0[0])))

    # A member is fenced while holding a grant; its range is settled and the blocks are re-granted.
    fence_id = "fe" * 16
    store.put(p.key(S.rest("fence", m2, 1)), M.FENCE_RECORD.encode({
        "v": 1, "participant_id": m2, "incarnation": 1, "participant_term": 1, "reason": "session-loss",
        "revoke_id": fence_id, "fenced_unix_ms": clock[0], "destination_set_cid": ids.cid(b""),
        "destination_count": 0, "route_generation": 1, "source_generation": 1, "source_revision": 1,
        "final_heartbeat_seq": 1, "term": 1}))
    record("issue m2 fenced", auth.issue(m2, 1, 1))
    record("settle m2", safely(lambda: auth.settle(m2, 1, fence_id)))
    clock[0] += 600_000
    g3 = record("issue m3 seq0 after settle", auth.issue(m3, 1, 0))
    if getattr(g3, "ok", False):
        t3 = parts_of(g3)
        rid3 = g3.body["range_id"]
        # A learner's report alone no longer quarantines a block (two colluding learners could
        # halt grants that way). The base trace has this block quarantined, so here the
        # authority's own check of its corpus copy confirms the report: with that the default
        # path writes the same rows as 589306942.
        auth.manifest.verify_block_trusted = lambda _member, _block_idx: "corrupt"
        record("report corrupt m3 p0", safely(lambda: auth.report_corrupt_block(m3, 1, rid3, 0, "digest_mismatch")))
        del auth.manifest.verify_block_trusted
        record("complete m3 p1", auth.complete(m3, 1, body_of(rid3, 1, t3[1])))

    # Lead cap: issue until refused.
    for seq in range(1, 9):
        res = record(f"issue m1 seq{seq} towards the lead cap", auth.issue(m1, 1, seq))
        if not res.ok:
            break
    for n in range(2):
        maintain(f"maintain late #{n}")

    # A backlog of terminal grants: one member with six saved replies, others with one or two.
    # Maintenance discovers it, more work finishes meanwhile, and it drains over several calls.
    tb = parts_of(g0b)
    record("complete m0 seq1", auth.complete_many(m0, 1, [body_of(g0b.body["range_id"], i, t) for i, t in enumerate(tb)])[-1])
    for seq in range(1, 7):
        issue_and_complete(m3, seq, f"backlog m3 seq{seq}")
    issue_and_complete(m0, 2, "backlog m0 seq2")
    auth._maintenance_snapshot()
    record("maintenance snapshot", pending=pending_view())
    issue_and_complete(m1, 3, "after snapshot m1 seq3")
    issue_and_complete(m0, 3, "after snapshot m0 seq3")
    auth._maintenance_snapshot()
    record("maintenance snapshot after more work", pending=pending_view())
    for n in range(3):
        maintain(f"maintain backlog #{n}")
    record("counters final", counters=G.COUNTERS.decode(store.get(p.key("counters"))[0].value))

    # The relay's DynGrant handlers on the same authority.
    handlers, context, stops = _handlers(auth, ro)
    try:
        def call(method, pid, body, inc=1):
            ctx = SimpleNamespace(participant_id=pid, incarnation=inc, deadline=time.monotonic() + 30,
                                  cancel=threading.Event(), binding=SimpleNamespace(**binding), context=context)
            try:
                return handlers[method](ctx, cbor.encode(body))
            except DynError as exc:
                return SimpleNamespace(status=exc.status, body=b"", retry_after_ms=0)
            except T.Refuse as exc:
                return SimpleNamespace(status=exc.status, body=b"", retry_after_ms=0)

        def handler_record(step, result):
            raw = bytes(getattr(result, "body", b"") or b"")
            return record(step, SimpleNamespace(status=result.status, retry_after_ms=getattr(result, "retry_after_ms", 0)),
                          reply=cbor.decode(raw) if raw else None)

        hi = call("Issue", m0, dict(participant_id=m0, incarnation=1, request_seq=4))
        handler_record("handler Issue m0 seq4", hi)
        handler_record("handler Issue m0 seq4 replay", call("Issue", m0, dict(participant_id=m0, incarnation=1, request_seq=4)))
        handler_record("handler Issue wrong caller", call("Issue", m1, dict(participant_id=m0, incarnation=1, request_seq=9)))
        raw = bytes(getattr(hi, "body", b"") or b"")
        if raw:
            rid_h = cbor.decode(raw)["range_id"]
            grant = G.RANGE.decode(store.get(p.key(S.rest("range", rid_h)))[0].value)
            th = [int(x["tokens"]) for x in auth.manifest.parts(grant["visit_interval"])]
            for part, tok in enumerate(th):
                handler_record(f"handler Complete m0 p{part}", call("Complete", m0, body_of(rid_h, part, tok)))
            handler_record("handler Complete m0 p0 replay", call("Complete", m0, body_of(rid_h, 0, th[0])))
            handler_record("handler Complete m0 p0 fork", call("Complete", m0, body_of(rid_h, 0, th[0] + 1)))
        handler_record("handler Abandon without fence", call("Abandon", m1, dict(fence_id="ab" * 16)))
        handler_record("handler Abandon settled member", call("Abandon", m2, dict(fence_id=fence_id)))
        handler_record("handler Issue m3 seq7", call("Issue", m3, dict(participant_id=m3, incarnation=1, request_seq=7)))
    finally:
        for stop in reversed(stops):
            try:
                stop()
            except Exception:
                pass
    record("end", counters=G.COUNTERS.decode(store.get(p.key("counters"))[0].value))
    return trace


def main(argv) -> int:
    work, out = Path(argv[1]), Path(argv[2])
    dumps: dict = {}
    trace = run_scenario(work, dumps=dumps)
    out.write_text(json.dumps({"scenario": "grants default path", "steps": trace}, indent=1, sort_keys=True) + "\n")
    out.with_suffix(".dumps.json").write_text(json.dumps(dumps, sort_keys=True))
    print(f"{len(trace)} steps -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
