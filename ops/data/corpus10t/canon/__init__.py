"""Canonical corpus build: global dedup (T0-T6) and the deterministic block assembler.

Spec: reports/next_model/DATA_MIX_PLAN.md v8.11 sections 0.2.1, 5, 6, 11 and 14. Design notes: DESIGN.md next to
this file. Stages (``python -m canon <stage> --config C``, with ``ops/data/corpus10t`` on PYTHONPATH):

  t0        boundary inventory: per-member EOS-piece vs logical-doc reconciliation (gate input)
  t1        signature pass: decode o200k shards -> normalize in memory -> exact hash + MinHash band keys (no text kept)
  t0map     verified document map: T1 piece hashes reconciled with the build's signature rows; literal-EOS merges
  t1fix     signatures for reassembled (merged) documents
  t2        global exact + LSH dedup, verification, star clustering, canonical choice, cluster metadata
  t4        decontam (rule v2) re-run where the member's own pass does not cover the canonical text
  t5        family-level hold-outs
  t3        canonical write: doc-aligned ~64k-token zstd blocks + sidecars, seeded one-time doc shuffle
  t6        verify (re-read checksums, tokenizer spot check, accounting identities)

``assembler.py`` and ``reader.py`` are standalone (numpy + zstandard only) so third parties can run them against the
published corpus without this package.
"""
