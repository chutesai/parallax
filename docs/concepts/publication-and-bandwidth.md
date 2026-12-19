# Publication and bandwidth

This page covers the byte formats a trunk version is published in, how compression is sealed, how offers are
coded for upload, the relay's egress budget and intake caps, and mirrors.

## What is published

For every fragment version a trunk home publishes one signed record and, for an `UPDATE` record, one blob.
The blob is named by the hash of its bytes, and that name (`blob_cid`) is inside the signed record. A learner
installs the blob, recomputes the digest of the state it gets and compares it with the digest in the record.
Bytes that give another state are not installed, whatever container or coding carried them.

## Blob formats

| Format | Sealed key in `legacy_trunk_home` | Production class | Module |
|---|---|---|---|
| Standard blob | none (the default) | n/a | [publish.py](../../mesh/runtime/trunk_syncer/publish.py), [install.py](../../mesh/runtime/trunk_syncer/install.py) |
| Exact delta | `exact_publication` | ALLOWED | [exact_delta.py](../../mesh/runtime/trunk_syncer/exact_delta.py) |
| Compressed container | `publication_zstd_level` with `publication_zstd_library` | ALLOWED, only as a pair | [zblob.py](../../mesh/runtime/trunk_syncer/zblob.py) |
| Coarse grid | `publication_grid` | PROOF-ONLY | [pub_grid.py](../../mesh/runtime/trunk_syncer/pub_grid.py) |
| Sparse additive | `publication_additive` | PROOF-ONLY | [pub_additive.py](../../mesh/runtime/trunk_syncer/pub_additive.py) |
| Chain compaction | `sync_compact` | PROOF-ONLY | [compact.py](../../mesh/runtime/trunk_syncer/compact.py) |

The classes are rows of `POLICY_TABLE` in [production_policy.py](../../mesh/control/production_policy.py).

### Standard blob

The whole outer update of the fragment is quantized to 4 bits per parameter with one scale per block and
encoded densely: 0.5 byte per parameter, whether or not a parameter's published value changes. The install
adds the decoded update to the published 16-bit state in 32-bit floating point and rounds back to 16 bits,
round to nearest even. With `publication_residual` sealed the home keeps what quantization and rounding
dropped and adds it to the next update.

### Exact delta

The blob encodes what an install changes: the wrapping 16-bit difference between the new and the old bit
pattern, for the positions where it is not zero. Applying it gives the new state bit for bit. The encoder
picks the smallest of its layouts. The encoding is a pure function of the two states and uses no compression
library, so a replay reproduces the same bytes.

### Compressed container

A blob is wrapped in a container (`MTZB` header, the raw length, one zstd frame) when that is smaller. The
container is the published blob: its content id is the record's `blob_cid`, and relays store and serve it
unchanged.

Two things are sealed together:

- `publication_zstd_level`, 1 to 19.
- `publication_zstd_library`, of the form `<binding>:<libzstd version>`, for example `zstandard:1.6.0`.
  zstd output differs between library versions and bindings. With the library sealed, a home publishes only
  through that binding at that version (`check_library` refuses any other at the home's start and at every
  wrap) and writes the frame one way: content size declared, no checksum, no dictionary id.

A replay does not rebuild the container. The record carries the content id of the blob inside the container
(`pub.zin0` to `pub.zin7`), and a replay compares the blob it rebuilds with that.

The decompressor runs on bytes from the network and is bounded before it allocates: the declared raw length
may not exceed `max_raw_bytes` of the fragment, and the zstd frame header must declare exactly that length.

`launch_common.py finalize` seals the pair with `--trunk-publication-zstd-level` and
`--trunk-publication-zstd-library`. `zblob.library_identity()` prints the value for the library of the host
that runs the homes.

## Offer coding

With `legacy_trunk_home.offer_coding` sealed as `compact1`
([csrc_compact.py](../../mesh/runtime/backbone/csrc_compact.py)) a learner writes each sparse frame with
ascending positions inside every block and uploads it in a compact coding: positions as one-byte gaps, and
the metadata, values and gaps each as a zstd frame. The relay expands the upload to the standard frame before
anything else reads it and checks the result against the content id in the envelope the learner signed. What
the relay stores, what a home merges and what a replay reads is the standard frame. A wrong expansion can
only be refused. `finalize` seals the key with `--trunk-offer-coding compact1`.

## Relay egress budget

`legacy_trunk_home.relay_egress_budget` is REQUIRED in a production run with `refuse` set to true
([trunk_egress.py](../../mesh/runtime/backbone/trunk_egress.py)). A relay counts the model bytes it serves
on trunk reads per caller over a moving hour.

- A read is counted against the caller's address, and against the node id the caller names at that address.
  The node budget is `mib_per_learner_hour`. The address budget is `mib_per_address_hour`, by default four
  times the node budget.
- All addresses of one IPv6 /64 network count as one address.
- The first time a caller passes a budget in an hour the relay raises an alarm. With `refuse` true it refuses
  further reads from that caller until its hour has drained.
- A read is checked and counted in one step before it is served.

Trunk reads carry no signature, so the node id is a claim. Many learners behind one address need the address
budget sealed for them.

## Relay intake caps

Four keys of `legacy_trunk_home` bound what learners can park on a relay
([trunk_home.py](../../mesh/runtime/backbone/trunk_home.py)). All four are REQUIRED and nonzero in a
production run.

| Key | Bounds | Refusal |
|---|---|---|
| `max_inc_per_learner_round` | Slots one learner may hold for one round of one fragment (1 to 4) | `learner_limit_exceeded` |
| `max_bytes_per_learner_round` | Bytes one learner may hold for one round of one fragment | `learner_limit_exceeded` |
| `max_pending_envelopes` | Envelopes waiting on one relay for one home to ingest | `home_busy`, retryable |
| `max_pending_bytes` | Bytes waiting on one relay for one home to ingest | `home_busy`, retryable |

## Mirrors

Two mirror mechanisms exist. Both serve content-addressed bytes and are trusted for nothing: the reader
recomputes the name and drops bytes that do not match.

- Blob mirror for the model export ([blob_mirror.py](../../mesh/participant/blob_mirror.py)). A plain HTTP
  server over a directory of files named by content id. It holds no key. A learner names mirrors and a local
  cache in its own local options (`blob_mirror_urls`, `blob_cache_dirs`, `blob_cache_write` in
  [local_options.py](../../mesh/participant/local_options.py)). A mirror that fails or lies is skipped and
  the next source is tried, ending at the relays. Start one with:

  ```
  python -m mesh.participant.blob_mirror --directory <dir> --port <port>
  ```

- Distribution tier for published trunk blobs ([dist.py](../../mesh/runtime/trunk_syncer/dist.py), sealed
  `legacy_trunk_home.dist_mirrors`). The home pushes a blob to mirrors before it commits the record, and
  learners fetch by outbound HTTP from the mirrors the record names, then from the relay. This key is
  PROOF-ONLY. The opt-in learner server of
  [dist_serve.py](../../mesh/runtime/trunk_syncer/dist_serve.py) belongs to this tier
  (`dist_mirrors.volunteers`). It is the one component that listens on a learner's machine.

In a production run every trunk blob comes from a relay.

## See also

- [training-round.md](training-round.md)
- [trunk-fragments-and-homes.md](trunk-fragments-and-homes.md)
- [outages-and-takeover.md](outages-and-takeover.md)
- [admission-and-run-object.md](admission-and-run-object.md)
