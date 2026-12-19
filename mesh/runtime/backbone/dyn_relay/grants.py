"""C-RC2-24 S1-only T-31 producer. Package G replaces this in S2."""

import base64
from dataclasses import dataclass

from mesh.control import members as M
from mesh.control import schema as S
from mesh.control import txn as T
from mesh.control.client import Cmp, prefix_end
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class _EmptyPrefix(Cmp):
    """etcd's conjunctive VERSION=0 range compare, including concurrent inserts."""

    def to_json(self):
        return dict(
            super().to_json(),
            range_end=base64.b64encode(prefix_end(self.key.encode())).decode(),
        )


class EmptyGrants:
    def __init__(self, store, partition, binding, leader, run_object):
        self.store, self.p, self.binding = store, partition, binding
        self.leader, self.ro = leader, run_object
        self._counters_ready = False
        T.require_service(leader, partition, "data")

    def _base(self, reads):
        tx = T.Txn(self.p).lineage(self.binding).leader(self.leader, service="data")
        tx.policy(reads.get("policy"))
        # [DECISION] The transaction's range compares prove both prefixes empty
        # at the effect cut. Diagnose a failed compare below; successful T-31
        # decisions need no duplicate historical empty-prefix round trips.
        for prefix in ("grant-index/", "range/"):
            tx.compares.append(_EmptyPrefix(self.p.key(prefix), "VERSION", "EQUAL", 0))
        return tx

    def _commit(self, q, payload, keys, build):
        scope = "grants.empty"
        index = S.rest("replay", "index", scope)
        phash = T.payload_hash(payload)

        def effect(reads):
            tx = build(reads)
            tx.charge_replay(
                scope,
                reads.get(index),
                live_window=self.ro["replay_window_keys"],
                source_lineage=self.binding["lineage_id"],
            )
            tx.receipt(q, phash, "OK", self.binding)
            return tx

        def classify(reads):
            for prefix in ("grant-index/", "range/"):
                rows, _, _, _ = self.store.range(
                    self.p.key(prefix),
                    prefix_end(self.p.key(prefix).encode()),
                    revision=reads.revision,
                    limit=1,
                )
                if rows:
                    return D.REFUSED_STATE
            return None

        return T.commit(
            self.store,
            self.p,
            q=q,
            phash=phash,
            read_suffixes=["lineage", "policy", self.leader.suffix, index, *keys],
            build=effect,
            classify=classify,
        )

    def settle(self, pid, inc, rid):
        fk = S.rest("fence", pid, inc)
        ak = S.rest("abandon", pid, inc)
        ck = S.rest("abandon", pid, inc, rid, 0)
        done = S.rest("abandon-complete", rid)
        indexes = [S.rest("grant-index", pid), S.rest("grant-index", pid, inc)]

        def fenced(reads):
            tx = self._base(reads)
            fence = reads.decoded(fk, M.FENCE_RECORD)
            if fence is None or (
                fence["participant_id"],
                fence["incarnation"],
                fence["revoke_id"],
            ) != (pid, inc, rid):
                raise T.Refuse(D.REFUSED_STATE, "missing matching grants-local fence")
            tx.row(fk, reads.get(fk))
            for key in indexes:
                if reads.get(key) is not None:
                    raise T.Refuse(D.REFUSED_STATE, "grant-index exists")
                tx.absent(key)
            return tx

        if (
            not self._counters_ready
            and self.store.get(self.p.key("counters"))[0] is None
        ):

            def initialize(reads):
                tx = fenced(reads)
                if reads.get("counters") is not None:
                    raise T.Refuse(D.REFUSED_STATE, "counters already initialized")
                # [DECISION] Guarded S1 initialization has zero quota: it grants
                # no issuing authority. Never repair or reset an existing counter.
                counters = dict(
                    v=1,
                    term=1,
                    index_cid=ids.cid(cbor.encode([])),
                    **{
                        k: 0
                        for k in (
                            "served",
                            "completed",
                            "abandoned",
                            "outstanding",
                            "allocation_cursor",
                            "clock_seq",
                            "young_outstanding",
                            "quota",
                            "young_quota",
                            "active_range_counts",
                        )
                    },
                )
                return tx.absent("counters").put("counters", cbor.encode(counters))

            out = self._commit(
                T.q_key("s1-grants-init"),
                {"kind": "S1-zero-counters"},
                [fk, "counters", *indexes],
                initialize,
            )
            if not out.ok:
                return out
        # A scheduling hint for this eight-attempt producer only. Every abandon
        # builder still reads, validates and compares the actual counter row.
        self._counters_ready = True

        def abandon(reads):
            tx = fenced(reads)
            row = reads.get("counters")
            if row is None:
                raise T.Refuse(D.REFUSED_STATE, "missing counters")
            counters = cbor.decode(row.value)
            fields = {
                "v",
                "term",
                "index_cid",
                "served",
                "completed",
                "abandoned",
                "outstanding",
                "allocation_cursor",
                "clock_seq",
                "young_outstanding",
                "quota",
                "young_quota",
                "active_range_counts",
            }
            if (
                not isinstance(counters, dict)
                or set(counters) != fields
                or counters["v"] != 1
                or any(
                    type(counters[k]) is not int or counters[k] < 0
                    for k in fields - {"index_cid"}
                )
                or not ids.is_cid(counters["index_cid"])
            ):
                raise T.Refuse(D.RECORD_REJECTED, "invalid GrantCounters")
            if any(
                counters[k] != 0
                for k in (
                    "served",
                    "completed",
                    "abandoned",
                    "outstanding",
                    "young_outstanding",
                    "active_range_counts",
                    "allocation_cursor",
                )
            ):
                raise T.Refuse(D.REFUSED_STATE, "S1 counters are not zero-range")
            for key in (ak, ck, done):
                if reads.get(key) is not None:
                    raise T.Refuse(
                        D.REFUSED_STATE, "settlement exists without operation receipt"
                    )
                tx.absent(key)
            chunk = dict(
                v=1,
                participant_id=pid,
                incarnation=inc,
                fence_id=rid,
                chunk=0,
                range_ids=[],
                tokens_settled=0,
                cursor=1,
                outstanding_after=0,
                term=1,
            )
            proof = dict(
                v=1,
                participant_id=pid,
                incarnation=inc,
                fence_id=rid,
                revoke_id=rid,
                outstanding=0,
                cursor=1,
                term=1,
                abandon_receipt_digest=ids.sha256(cbor.encode([chunk])),
                settled_ranges_cid=ids.cid(cbor.encode([])),
            )
            # [DECISION] Part A's per-incarnation abandon row is a zero-count
            # summary; Part B's chunk is the canonical digest-bearing receipt.
            summary = dict(
                v=1,
                participant_id=pid,
                incarnation=inc,
                fence_id=rid,
                abandoned=0,
                credited=0,
                result="DONE",
                cursor=1,
                term=1,
            )
            return (
                tx.row("counters", row)
                .put(
                    "counters",
                    cbor.encode(
                        dict(
                            counters,
                            term=counters["term"] + 1,
                            clock_seq=counters["clock_seq"] + 1,
                        )
                    ),
                )
                .put(ak, cbor.encode(summary))
                .put(ck, cbor.encode(chunk))
                .put(done, cbor.encode(proof))
            )

        return self._commit(
            T.q_key("abandon", pid, inc, rid, 0),
            dict(participant_id=pid, incarnation=inc, fence_id=rid, chunk=0),
            [fk, "counters", ak, ck, done, *indexes],
            abandon,
        )
