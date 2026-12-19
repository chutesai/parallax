"""Failing-first regression test for CommittedCut.terminal_work() under canon_server runs.

Under data_source='canon_server', RunObject seals canon_corpus (canon_manifest_cid)
instead of corpus_manifest_cid. Previously CommittedCut.terminal_work() called
self.corpus_manifest().parts(grant['visit_interval']), raising
REFUSED_PREDECESSOR ('run has no corpus') whenever a learner had to resolve an
UNKNOWN_COMMIT Complete receipt from an accepted ControlHead (e.g., during WAN loss
or rolling relay upgrades), permanently deadlocking grant completion.
"""
from __future__ import annotations

import unittest

from mesh.control import schema as S, txn as T
from mesh.data.canon_authority_state import canon_parts_from_interval
from mesh.runtime.committed_reads import CommittedReadCut, RecordRead
from mesh.wire import cbor, ids


class TestCanonTerminalWork(unittest.TestCase):
    def test_terminal_work_resolves_canon_server_grant_without_corpus_manifest_cid(self) -> None:
        binding = {
            "run_genesis_id": "11" * 16,
            "run_id": "22" * 16,
            "lineage_id": "33" * 16,
        }
        visit_interval = {
            "kind": "canon_range",
            "manifest_revision": 0,
            "manifest_digest": "ab" * 32,
            "manifest_merkle_root": "cd" * 32,
            "member": "fwhq_sel",
            "epoch": 0,
            "rank_start": 0,
            "rank_end": 2,
            "block_indices": [10, 11],
            "part_tokens": [32768, 32768],
        }
        sealed_parts = canon_parts_from_interval(visit_interval)
        self.assertEqual(len(sealed_parts), 2)
        grant_id = "aa" * 16
        grant = {
            "visit_interval": visit_interval,
            "part_count": len(sealed_parts),
            "tile_parts_cid": ids.cid(cbor.encode(sealed_parts)),
            "token_count": sum(p["tokens"] for p in sealed_parts),
        }

        body = dict(range_id=grant_id, part=0, tokens=sealed_parts[0]["tokens"])
        body["payload_hash"] = T.payload_hash(body)
        q = T.q_key("complete", grant_id, 0)
        semantic = {
            "q": q,
            "payload_hash": T.payload_hash(body),
            "result": "OK",
            "affected_keys": [S.rest("part", grant_id, 0)],
        }
        receipt = {
            **binding,
            **semantic,
            "decision_digest": ids.sha256(cbor.encode(semantic)),
        }

        cut = CommittedReadCut.__new__(CommittedReadCut)
        cut._run = {
            "data_source": S.DATA_SOURCE_CANON_SERVER,
            "canon_corpus": {"canon_manifest_cid": ids.cid(b"canon-manifest")},
        }
        cut.binding = dict(binding)
        cut.head_cid = ids.cid(b"head")
        cut._issued_record = lambda gid: (grant, "0", RecordRead(cbor.encode(grant), None))
        cut._completion_receipt = lambda gid, part, home="0": (
            receipt,
            RecordRead(cbor.encode(receipt), None),
        )
        cut._check_current = lambda: None

        tw = cut.terminal_work(grant_id, [0])
        self.assertEqual(tw.completed_input_tokens, 32768)
        self.assertEqual(len(tw.records), 2)


if __name__ == "__main__":
    unittest.main()
