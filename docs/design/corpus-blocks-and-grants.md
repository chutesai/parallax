# Corpus blocks and grants

The corpus is stored as blocks of tokens, served over HTTPS by canon servers and replicas, and handed to
learners in grants written by one data authority. This note covers the block format, the servers, the
schedule, grants and quarantine.

## Block format on disk

Defined in [blockfmt.py](../../ops/data/corpus10t/canon/blockfmt.py). The format name is
`canon_blocks:1`. A corpus is a set of members; each member is a directory `blocks/<member>/` holding:

- `index.json`: files, block counts, token counts and the SHA-256 of every file.
- `<member>-<NNNNN>.blk`: concatenated zstd frames, one per block. A block's raw bytes are little-endian
  `u32` tokens. An end-of-sequence token (199999) follows an entry that is a document's final chunk.
- `<member>-<NNNNN>.side.npz`: the sidecar of that file. Per block it holds the frame's byte range, the
  token count, the SHA-256 of the raw bytes, a class, and entry offsets. Per entry it holds a document
  id, family and cluster ids, chunk index and count, token offset and length, and flags.

A document never straddles a block. A long document's non-final chunks each fill a block, and the reader
keeps those blocks in order. `MemberBlocks.open` checks every sidecar against the digest in
`index.json`; `read_block` checks the decompressed bytes against the sidecar's digest.

## The manifest and the trust chain

[canon_schedule.py](../../mesh/data/canon_schedule.py) builds a manifest (`dataserve_manifest:2`) from
the member indexes. For each member it records `index_sha256`, a Merkle root over the file entries
(`files_merkle_root`) and optionally a Merkle root over every block (`blocks_merkle_root`). The manifest
is signed with the control-service key.

The run object seals `canon_corpus.manifest_cid`, `manifest_digest`, `manifest_merkle_root`,
`tokenizer_sha256` and `val_digests` ([canon_trust.py](../../mesh/data/canon_trust.py)). A learner can
therefore check a block with no trust in the server that sent it:

```mermaid
flowchart LR
  RO[Run object] --> M[Signed manifest]
  M --> MR[Member Merkle root]
  MR --> FR[File root]
  FR --> LF[Block leaf]
  LF --> B[Block bytes]
```

The block leaf hashes the token count, the SHA-256 of the raw tokens, the class and the digest of the
entry metadata (`block_leaf_hash`). `verify_block_commitment` checks the decompressed length, the
SHA-256, and the Merkle path up to the manifest. A manifest revision must chain to the previous digest
and may not change an existing member's roots or block counts (`verify_canon_revision`).

## Canon server and replica tier

[canon_server.py](../../mesh/data/canon_server.py) is an asynchronous HTTP/1.1 server with TLS. It holds
no signing key: the Merkle roots are sealed in advance.

| Path | Returns |
|---|---|
| `/v1/manifest.cbor`, `/v1/manifest` | The signed manifest |
| `/v1/block/<member>/<index>` | One block frame |
| `/v1/blocks/<member>?ids=...` | Up to 32 block frames |
| `/v1/auth/member/<participant>/<incarnation>` | Membership lookup, used by replicas |

Every read is authenticated. The request carries the learner's identity, a timestamp, a nonce and an
Ed25519 signature over method, path and the run's ids (`sign_block_http_request`).
`FleetMemberAuthenticator` checks the signature, the clock skew, nonce reuse, and that the identity is a
live member that has not been fenced. A backend outage answers 503 so that the caller retries.

A replica is the same program started with `--upstream-url`. `CanonReplicaStore` keeps a bounded disk
cache, coalesces concurrent requests for one path, authenticates to its upstream with its own key and a
pinned TLS certificate digest, and verifies each block frame against the manifest before it caches or
serves it. It can pre-fill a window of upcoming blocks (`--hot-window-blocks`) and continues to serve
cached blocks while the origin is down. Grants are not served here.

In a production run `canon_corpus.block_server_urls` must be `https://` URLs
([production_policy.py](../../mesh/control/production_policy.py)).

## Schedule

The schedule decides which block comes next. [canon_schedule.py](../../mesh/data/canon_schedule.py):

- Each member has a weight in the stage mix and a cap on repetitions. An absent member's share is not
  moved to its siblings beyond their caps.
- Within a member and an epoch, block order is a keyed Feistel permutation of `0..n_blocks-1`
  (`feistel_perm`), computed in constant memory.
- `seam_safe_epoch_block` swaps blocks so that a block from the last tenth of one epoch does not appear
  in the first tenth of the next.

The scheduler state, the reclaim queue and the quarantine list live in the control store
([canon_authority_state.py](../../mesh/data/canon_authority_state.py)), so a restart of the data
authority continues from the same position.

## Grants

[grants.py](../../mesh/data/grants.py) is the single data authority. A grant is a `grant-range` row in
the control store: a range id, the learner's identity and incarnation, a `visit_interval`, token counts
and a state. The `visit_interval` names the manifest revision and digest, the member, the epoch, a rank
range and the block indices.

A learner calls `Issue`, `Complete` and `Abandon` on a relay
([dyn.proto](../../mesh/runtime/backbone/dyn.proto), service `DynGrant`). Each call is a signed RPC.
Every state change is a guarded control-store transaction; no local counter authorises an allocation.
The sealed `grant_runtime` block bounds how many requests one identity may have waiting and how many it
may send per window.

A completed grant leaves a `completed-grant` record. When the sealed update guards require it, a trunk
offer cites the range ids of the grants it was trained on, and the trunk home takes tokens and steps from
those records ([grant_citation.py](../../mesh/guards/grant_citation.py)).

A grant is not a signed object. Its authority is the control store row.

## Quarantine

A learner that finds a block whose digest does not match calls `report_corrupt`
([canon_stream.py](../../mesh/data/canon_stream.py)). `record_corrupt_report` then applies these rules:

- The block is moved away from the reporter and offered to another learner.
- Reports from learners never quarantine a block. A sealed number of distinct reporters
  (`corrupt_quarantine_threshold`, at least 2 in production) raises the alarm
  `CANON_BLOCK_SUSPECT_UNVERIFIED`.
- The trusted side checks the block against the sealed digest itself. A failed check quarantines the
  block at once (`CANON_CORRUPTION_ALARM_QUARANTINED`). A passed check makes the report false; after
  three false reports a reporter's reports are refused.
- More than five trusted quarantines within an hour halt all further grants
  (`CANON_QUARANTINE_CIRCUIT_BREAKER_TRIPPED`).

## See also

- [Training round](../concepts/training-round.md)
- [Wire formats](../reference/wire-formats.md)
- [Who checks what](../security/who-checks-what.md)
- [Threat model](../security/threat-model.md)
