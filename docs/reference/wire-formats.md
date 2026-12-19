# Wire formats

The byte formats that exist in the code: where each is defined, who produces it and who consumes it,
with field lists taken from the definitions.

## Formats

| Format | Defined in | Produced by | Consumed by |
|---|---|---|---|
| Canonical CBOR | [cbor.py](../../mesh/wire/cbor.py) | Every signer | Every verifier |
| Signed envelope | [envelope.py](../../mesh/wire/envelope.py) | Root key, control-service key, learners | Trusted processes, learners, sidecar |
| Content id, key id, participant id | [ids.py](../../mesh/wire/ids.py) | Anyone | Anyone |
| Relay RPC framing | [dyn.proto](../../mesh/runtime/backbone/dyn.proto) | Learners | Relays |
| Relay bulk and trunk messages | [backbone.proto](../../mesh/runtime/backbone/backbone.proto) | Learners, trunk homes, owner hosts | Relays |
| Run object | [schema.py](../../mesh/control/schema.py) | Launch tooling | Every process |
| Genesis | [schema.py](../../mesh/control/schema.py) | Launch tooling | Every process, sidecar |
| Canon block frame | [canon_server.py](../../mesh/data/canon_server.py) | Canon servers, replicas | Learners, replicas |
| Offer envelope and version record | [wire.py](../../mesh/runtime/trunk_syncer/wire.py) | Learners; trunk homes | Relays, trunk homes, learners, checkers |
| Offer packet (`CSRC`) and result (`CSRR`) | [csrda_wire.py](../../mesh/runtime/backbone/csrda_wire.py) | Learners; trunk homes | Trunk homes; learners |
| Publication blobs (`MTXD`, `MTAU`, `MTZB`) | [exact_delta.py](../../mesh/runtime/trunk_syncer/exact_delta.py), [pub_additive.py](../../mesh/runtime/trunk_syncer/pub_additive.py), [zblob.py](../../mesh/runtime/trunk_syncer/zblob.py) | Trunk homes | Learners, checkers |

## Canonical CBOR

One deterministic encoding for every signed document. The value model is unsigned and negative
integers, byte strings, text strings, booleans, arrays and maps with text keys. There is no float, no
null and no tag. A 64-bit float travels as an 8-byte byte string (`f64be`).

The decoder rejects indefinite lengths, non-shortest integer and length encodings, duplicate map keys,
map keys out of order, nesting deeper than 8, and trailing bytes. `decode` re-encodes and requires
equality with the input.

## Signed envelope

A canonical CBOR map with exactly five keys:

| Key | Value |
|---|---|
| `v` | 1 |
| `alg` | `"Ed25519"` |
| `signer_key_id` | Key id of the signer (34 bytes) |
| `body` | Canonical CBOR bytes of the record, as a byte string |
| `sig` | 64-byte signature |

The signed bytes are `u16be(len(domain)) || domain || body`, with `domain = "parallax/<record>/v1"`. The
record name must be in `SIGNED_RECORDS`. Size caps per record are in `ENVELOPE_LIMITS`; the default is
64 KiB, and 256 KiB for `run-object`.

Validator quorum records use a different container: `{v, body, signatures}`, where each signature entry
is `{validator_id, signer_key_id, sig}` ([ownership_epoch.py](../../mesh/control/ownership_epoch.py)).

## Identifiers

| Id | Bytes |
|---|---|
| Content id | `01 55 12 20` then SHA-256 of the data (36 bytes) |
| Key id | `12 20` then SHA-256 of the 32-byte public key (34 bytes) |
| Peer id | `00 24 08 01 12 20` then the public key |
| Participant id | SHA-256 of the public key, 64 hex characters |

Trunk blobs and packets use a second convention: `"b2:"` followed by the BLAKE2b-256 hex digest
(`cid_of` in [wire.py](../../mesh/runtime/trunk_syncer/wire.py)).

## Relay protocol

Two protobuf files. Protobuf is framing only; signed bodies travel as canonical CBOR bytes.

`dyn.proto`, package `mesh.dyn.v1`:

- `Rpc`: `signed_rpc_auth` (a signed envelope), `protocol_version`, `body`.
- `StatusReply`: `status`, `retry_after_ms`, `body`, `refusal_reason`.
- Services: `DynJoin`, `DynSession` (`Heartbeat`, `Ready`, `PullView`), `DynGrant` (`Issue`,
  `Complete`, `Abandon`), `DynTrunk`, `DynBlob`, `DynPublication`, `DynProbe`, `DynRead`, `DynHandoff`,
  `DynFAA`.

`backbone.proto`, package `mesh.backbone`, one service `Backbone`:

- `Frame`: `header` (first frame only) and `payload`. Used by `Contribute`, `Deliver` and
  `PublishState`.
- `TrunkEnvelopeFrame`: `header`, `packet_index`, `payload`, `last`. The header holds `run_id`,
  `envelope_json`, a manifest of packets (`cls`, `kind`, `cid`, `nbytes`) and `seq`.
- `TrunkPublishFrame`: `header` and `payload`. The header holds `run_id`, `record_json`, `record_hash`,
  `total_bytes`, `phase`, `fragment_id`, `version`, `blob_cid`, `term`, `holder_id`, `lease_token`.
- `TrunkVersionItem`: `record_json`, `record_hash`, `version`, `kind`, `blob_cid`, `blob_available`,
  `blob_bytes`, `payload`, and a trailer with `head_version`, `head_digest`, `sealed`, `stale`.

Signatures on trunk calls travel in gRPC metadata headers: `x-mesh-trunk-node-auth` (learner),
`x-mesh-trunk-home-auth` and `x-mesh-trunk-record-sig` (home)
([trunk_auth.py](../../mesh/runtime/backbone/trunk_auth.py)).

## Run object

File `run-object.cbor`: a signed envelope with record name `run-object`, signed by the control-service
key. The body is a canonical CBOR map validated by `RUN_OBJECTS`.

Identity and protocol: `v`, `run_id`, `run_genesis_id`, `lineage_id`, `protocol_version_min`,
`protocol_version_max`, `domain_version`, `execution_profile`, `genesis_seed`.

Model and fleet: `geometry`, `model`, `packages`, `allowed_capacity_classes`, `rank_count`,
`weight_mode`, `timing`, `limits`, `route_map_cid`, `cluster_map_cid`.

Sealed blocks a production run requires: `open_admission`, `validator_quorum`, `transport_security`,
`update_guards`, `ownership_epochs`, `canon_corpus`, `legacy_trunk_home`, `relay_tier_policy`, and the
marker `production_launch`.

The full list with policy classes is in [sealed keys](sealed-keys.md).

## Genesis

File `cluster-genesis.cbor`: a signed envelope with record name `cluster-genesis`, signed by the root
key.

| Field | Type |
|---|---|
| `v` | 1, 2 or 3 |
| `run_genesis_id`, `run_id`, `cluster_id`, `lineage_id` | 32 hex characters each |
| `etcd_cluster_id` | Text |
| `initial_voters` | Set of peer ids |
| `control_service_cert_cid` | Content id |
| `created_unix_ms` | Time |
| `run_mode` (v3) | `production` or `proof` |
| `genesis_nonce` (v3) | 32 hex characters |
| `bootstrap_contributors_cid` (v2; optional in v3) | Content id |

In version 3, `run_genesis_id` is the first 16 bytes of
`SHA-256("mesh-run-genesis-v3\0" || run_mode || 0x00 || nonce || run_id || lineage_id)`.

## Canon block frame

One block as served over HTTP. Little endian.

```
"CNBK" | u16 version = 2 | u16 flags | u32 meta_len | u32 proof_len | u32 zstd_len
meta:   u32 blk_ntok | 32 bytes blk_sha256 | u32 blk_class | u32 n_entries
        n_entries entries of 48 bytes
proof:  canonical CBOR map (the Merkle path)
data:   one zstd frame; raw content is blk_ntok little-endian u32 tokens
```

An entry holds `gid` (u64), `family` (u64), `off`, `len`, `chunk`, `nchunks`, `mult`, `label` (u32 each),
`eos` (u8), a pad byte, `flags` (u16) and a reserved u32
([canon_index.py](../../mesh/data/canon_index.py), `ENTRY_WIRE_V2_DTYPE`). The parser is
`parse_block_frame`.

## Offer envelope and version record

Both are frozen dataclasses serialised as canonical JSON: sorted keys, no whitespace, no NaN.

`Envelope`, one per learner, fragment and version: `run_epoch`, `term`, `fragment_id`, `version`,
`node_id`, `incarnation`, `offer_id`, `c_tokens`, `c_steps`, `base_digest`, `lanes`, `step_s`,
`density`, `density_epoch`, `fragment_generation`, `nominal_tokens_per_step`, `nominal_sequence`,
`pacing`, `grant_ids` (at most 64). A lane holds `cls`, `g_norm`, `e_norm`, `fresh_cid`, `debt_cid`,
`fresh_bytes`, `debt_bytes`.

`VersionRecord`, one per fragment version: `run_epoch`, `term`, `fragment_id`, `version`, `kind`
(`UPDATE` or `NOOP`), `reason`, `digest`, `prev_digest`, `blob_cid`, `contributors`, `stats`,
`reduction`, `code_version`, `env_digest`, `final`. A contributor row holds `node_id`, `incarnation`,
`offer_id`, `c_tokens`, `c_steps`, `weight`, `per_class`, `disposition` (`accepted` or
`rejected:<reason>`), `step_s`, `density`, `fragment_generation`. Rows are sorted by node id.

## Offer packets and publication blobs

| Magic | Content | Header |
|---|---|---|
| `CSRC` | One learner's contribution for a fragment and class | magic, version 2, flags, fragment id, boundary index, box id, geometry hash, semantic hash, topology digest, reference hash, applied sequence, block size, value bits, key count |
| `CSRR` | A merged result; the standard published blob uses the 4-bit `hq4` value code | magic, version 2, flags, fragment id, boundary index, semantic hash, geometry hash, topology digest, contributor count, non-zero count, block size, result dtype, key count |
| `MTXD` | Exact delta between two bf16 states | version 1 (gap list) or 2 (bitmap), element count, changed count, escape counts |
| `MTAU` | Sparse additive update | version 1, form (1, 2 or 4), block 4096, element count, carried count |
| `MTZB` | zstd container around another blob | version 1, codec 1, raw length |

## See also

- [Who checks what](../security/who-checks-what.md)
- [Corpus blocks and grants](../design/corpus-blocks-and-grants.md)
- [Deterministic merge](../design/deterministic-merge.md)
- [Sealed keys](sealed-keys.md)
