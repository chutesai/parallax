# Admission and the run object

This page covers the signed run object and genesis, how the production policy classes every sealed key, how
a role pins the root public key, and how a learner is admitted by a validator quorum.

## The signature chain

A run has one root key. Three signed envelopes are verified in this order
([genesis.py](../../mesh/control/genesis.py), `verify_bootstrap_authority` and `verify_plan`):

```mermaid
flowchart TD
  ROOT[Root public key, pinned] --> CG[Cluster genesis]
  ROOT --> CERT[Control service certificate]
  CG -->|names by content id| CERT
  CERT -->|subject key signs| RO[Run object]
  CG -->|run ids and run mode must agree| RO
```

1. The cluster genesis is signed by the root key.
2. The control service certificate is signed by the root key. The genesis names it by content id. It must
   carry the `sign-head` capability and be inside its validity window, which is at most 180 days.
3. The run object is signed by the key the certificate names.
4. The genesis and the run object must name the same `run_genesis_id`, `run_id` and `lineage_id`.

A learner's join tool runs the same chain on what it fetched from the public-parameters server
([public_params.py](../../ops/launch/fine3/public_params.py), `_verify_run_object_chain`).

## The run object and sealed keys

The run object is one canonical CBOR map ([schema.py](../../mesh/control/schema.py), `RUN_OBJECT`). It holds
no floating point values: ratios are integers in parts per million. A sealed key is a key of that map or of
one of its nested blocks, for example `update_guards`, `open_admission`, `transport_security`,
`relay_tier_policy`, `ownership_epochs`, `canon_corpus` and `legacy_trunk_home`. Every process of the run
reads its parameters from the verified run object, so two processes cannot disagree about a parameter.

## Run mode

A version 3 genesis carries `run_mode`, either `production` or `proof`. The mode is bound into
`run_genesis_id`, which is a hash over the mode, a nonce, the run id and the lineage id
(`compute_bound_run_genesis_id`). `enforce_genesis_run_mode_binding` in
[production_policy.py](../../mesh/control/production_policy.py) then holds the run object to the mode:

- Under a `production` genesis the run object must carry `production_launch=True`, must not carry
  `proof_run=True`, and must pass the whole production policy.
- Under a `proof` genesis a run object with `production_launch=True` is refused.

A holder of the control service key therefore cannot replace a production run object with a proof run
object under the same genesis. A shape can be sealed for production only when
`is_production_launch_eligible` accepts it.

## The policy table

`POLICY_TABLE` in [production_policy.py](../../mesh/control/production_policy.py) has one row for every
sealed key, every template directive and every `prepare` and `finalize` flag. Each row has one class:

| Class | Meaning | Example row |
|---|---|---|
| REQUIRED | Must be sealed, and enabled where that applies, in a production run. | `run.update_guards`, `run.transport_security`, `run.ownership_epochs`, `update_guards.recorded_ledger`, `outage.generation_from_records` |
| ALLOWED | Optional in a production run, within the bounds the row states. | `legacy_trunk_home.publication_zstd_level`, `outage.relay_loss_wait_s` |
| PROOF-ONLY | Refused in a production run. Permitted in a proof run. | `run.native_kernels`, `legacy_trunk_home.publication_grid`, `legacy_trunk_home.dist_mirrors` |
| FORBIDDEN | Refused in every run. | `run.failpoints`, `run.rendezvous_enabled`, the trunk aggregation modes `trimmed_mean` and `coord_median` |

The table is enforced at three points: on the template and flags by `enforce_prepare_policy` and
`enforce_finalize_policy`, on a decoded run object by `enforce_run_object_policy`, and at the start of every
trusted process by `enforce_trusted_process_run_object_policy`. A key without a row is refused as
`REFUSED_UNCLASSIFIED_KEY`, and `check_table_completeness` reports sealed keys and flags that have no row.

A proof run is marked: `mark_proof_run` stamps `proof_run=True` into the run object and refuses to stamp a
run object that has `production_launch=True`. A trusted process refuses PROOF-ONLY keys in a run object that
carries neither marker.

## The root public key pin

Every trusted process resolves the root public key with `resolve_pinned_root_pubkey`. It accepts:

1. the 32 key bytes passed explicitly;
2. `MESH_ROOT_PUBKEY_HEX`;
3. a file path (`--root-pub`), which must lie outside the run directory and outside the work tree;
4. a SHA-256 fingerprint of the key (`--trust-root-sha256`), which is how a learner pins it.

A path inside the work tree is refused with `REFUSED_UNTRUSTED_ROOT_KEY_PATH`. A key that does not match a
given fingerprint is refused with `REFUSED_UNTRUSTED_ROOT_KEY_PIN`. Verification without a pinned key is
refused with `REFUSED_MISSING_PINNED_ROOT_KEY`. The function never reads a root key from the work tree
without an external pin.

## Open admission

Learners are not named in the run object. The sealed block `open_admission` names the validators' public
keys, `quorum_threshold`, `max_nodes`, `class_limits`, the coordinator keys and the revocation operator keys
([open_admission.py](../../mesh/control/open_admission.py), `validate_policy`). A production run needs at
least three validators and a threshold of at least two.

The path of one admission ([validator_admission_service.py](../../mesh/control/validator_admission_service.py)):

1. The learner builds an admission request with its public key, capacity class, a nonce and a timestamp, and
   signs it with its node key.
2. The coordinator sends the request to every signer in parallel. Its calls to the signers are signed with a
   coordinator key sealed in `open_admission.coordinator_pubkeys`.
3. Each signer holds one validator seed. It verifies the learner's signature, the run binding, the age of
   the request and the nonce, and applies rate limits, revocation, `max_nodes` and `class_limits`.
4. When at least `quorum_threshold` distinct valid signatures have arrived, the coordinator assembles the
   quorum envelope and publishes the admission record, with a hash-chained log entry and a signed log head,
   to the control store.
5. The learner verifies the quorum on the record (`verify_admission_record`) before it keeps it.

An admission record expires and covers a bounded range of incarnations. Verification of a record fails
closed on a missing quorum, on expiry and on a revocation record. A revocation request is accepted from a
sealed revocation operator key or from a validator quorum.

The signer and the coordinator refuse to run when the threshold is not a majority of the validators, because
two disjoint quorums could then sign two different log heads at one sequence number.

The launch tool starts the signers and the coordinator as plain HTTP servers
([launch_common.py](../../ops/launch/fine3/launch_common.py), `admission-signer` and
`admission-coordinator`).

## See also

- [roles-and-trust.md](roles-and-trust.md)
- [update-guards-and-checker.md](update-guards-and-checker.md)
- [outages-and-takeover.md](outages-and-takeover.md)
- [experts-and-owner-hosts.md](experts-and-owner-hosts.md)
