"""Finding from the first real dynamic run (a hardware run, 2026-12-15), for the admission lane.

Every trunk home logged, every two seconds for the whole run:

    failed reading signed ControlHead open-admit-log-head anchor: 'snapshot_cid'

The three readers that are meant to cross-check the admission log head against
the signed ControlHead (store reader used by trunk homes and the corpus server,
the relay runtime, and the learner's fleet provider) all look up
``src["snapshot_cid"]`` on a source-vector entry.  A schema-valid source-vector
entry has exactly {domain, partition, lineage_id, revision, digest}: the lookup
always raises KeyError, the provider returns None and the admission log is
verified against the store row and the local high-water mark only.  Nothing is
blocked by this (offers and grants proceed), but the ControlHead anchor is inert
on real hardware.  The open-admit-log-head row is exported into the head's
combined snapshot (HEAD_BUNDLE.snapshot_cid) for members/0.

This test is expected to fail until the admission lane fixes the readers; it is
marked xfail(strict) so the suite stays green and flips loudly when fixed.
"""
from __future__ import annotations

from hashlib import sha256
import logging
from types import SimpleNamespace

import pytest

from mesh.control import head_delivery, open_admission as OA, schema as S
from mesh.wire import cbor, envelope as _env, ids


# The expected-failure mark of the real-hardware lane is gone: on the integration branch the reader is fixed
# (design ruling), the test passes, and a strict expected failure that passes is reported as a failure.
def test_store_anchor_provider_reads_log_head_from_schema_valid_head(monkeypatch, caplog):
    ro = {"run_genesis_id": "a" * 32, "run_id": "b" * 32, "lineage_id": "c" * 32}
    log_head_row = cbor.encode({"seq": 2})
    elements = [dict(domain="members", partition="0", k=OA.KEY_LOG_HEAD, row=log_head_row)]
    combined = S.snapshot_bytes(elements)
    # Built by the real encoder: this is the only shape a source vector can have.
    source_vector = S.source_vector_bytes([
        dict(domain="members", partition="0", lineage_id="c" * 32, revision=7, digest=sha256(combined).digest()),
    ])
    bundle_raw = cbor.encode({"snapshot_cid": ids.cid(combined), "source_vector_cid": ids.cid(source_vector)})
    head = dict(ro, seq=5, head_bundle_cid=ids.cid(bundle_raw))
    head_raw = cbor.encode(head)
    current_raw = cbor.encode({"seq": 5, "body_cid": ids.cid(head_raw)})

    plain = SimpleNamespace(decode=cbor.decode, encode=cbor.encode)
    monkeypatch.setattr(S, "HEADS_CURRENT", plain)
    monkeypatch.setattr(S, "CONTROL_HEAD", plain)
    monkeypatch.setattr(S, "HEAD_BUNDLE", plain)
    monkeypatch.setattr(_env, "open_envelope", lambda raw: {"body": head_raw})
    monkeypatch.setattr(
        head_delivery, "read",
        lambda store, part, seq, rev: {
            "head": b"signed-head",
            "blobs": [(ids.cid(x), x) for x in (bundle_raw, source_vector, combined)],
        },
    )
    store = SimpleNamespace(get=lambda key, revision=None: (SimpleNamespace(value=current_raw), 1))

    provider = OA.make_store_head_log_head_provider(store, ro)
    with caplog.at_level(logging.WARNING, logger=OA.logger.name):
        got = provider()
    assert not [r for r in caplog.records if "anchor" in r.getMessage()], caplog.text
    assert got == log_head_row
