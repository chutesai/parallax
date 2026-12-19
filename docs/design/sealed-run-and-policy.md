# Sealed run and policy

One signed run object carries every parameter of a run, and one table decides which sealed keys a
production run must have, may have and may not have. This note describes both and the refusals they
produce.

## One run object

The run object is a canonical CBOR map in a signed envelope, stored as `run-object.cbor`. It is signed
with the control-service key. The control-service certificate and the genesis (`cluster-genesis.cbor`)
are signed with the root key. A process that verifies the run object therefore needs one input from
outside the run directory: the root public key.

`resolve_pinned_root_pubkey` in [production_policy.py](../../mesh/control/production_policy.py) accepts
the root key as 32 bytes, as a file path, or as a SHA-256 fingerprint. A path inside the run directory
or the work directory is refused with `REFUSED_UNTRUSTED_ROOT_KEY_PATH`. A run whose genesis is version
3 is refused without a pin (`REFUSED_MISSING_PINNED_ROOT_KEY`).

`verify_and_enforce_run_object_file` then does, in order:

1. Verify the genesis under the pinned root key.
2. Verify the control-service certificate under the root key and compare its content id with the one in
   the genesis.
3. Verify the run object's signature under the control-service key and decode it against the schema
   ([schema.py](../../mesh/control/schema.py), `RUN_OBJECTS`).
4. Apply the policy table to the decoded run object.
5. Check the process environment (see below).

## Run mode comes from the genesis

A version 3 genesis carries `run_mode`, either `production` or `proof`, and a nonce. `run_genesis_id` is
a hash over the mode, the nonce, the run id and the lineage id
(`compute_bound_run_genesis_id` in [schema.py](../../mesh/control/schema.py)). The mode is therefore
fixed by a root signature.

`enforce_genesis_run_mode_binding` compares the run object with that mode:

- A production genesis refuses a run object without `production_launch=True`, or one marked
  `proof_run=True`, with `REFUSED_GENESIS_MODE_MISMATCH`. It then applies the full production policy.
- A proof genesis refuses a run object with `production_launch=True`.

A trusted process does not need a `--production` flag to know which rules apply.

## The four policy classes

`POLICY_TABLE` in [production_policy.py](../../mesh/control/production_policy.py) has one row for every
sealed key, every template directive and every `prepare` and `finalize` flag.

| Class | Meaning |
|---|---|
| `REQUIRED` | Must be sealed, and enabled where that applies, on a production run. |
| `ALLOWED` | Optional on a production run. |
| `PROOF-ONLY` | Refused on a production run. Permitted on a proof run. |
| `FORBIDDEN` | Refused on every run. |

`check_table_completeness` lists keys and flags that have no row. `trusted_process_sealed_reads` parses
the source of the trusted processes and reports every sealed key they read, so a new read without a row
fails the completeness check. A key that reaches `classify_key` without a row is refused with
`REFUSED_UNCLASSIFIED_KEY`.

## How a production run is refused

`enforce_run_object_policy(run_object, production=True)` walks the run object:

| Condition | Refusal code |
|---|---|
| A `FORBIDDEN` key is present, or a forbidden switch is not `False` | `REFUSED_FORBIDDEN_KEY` |
| A `PROOF-ONLY` key is present | `REFUSED_PROOF_ONLY_KEY` (`REFUSED_PROOF_RUN_PROFILE` for `scale_profile`) |
| A `REQUIRED` key is absent or null | `REFUSED_MISSING_REQUIRED_KEY` |
| `production_launch` is not `True` | `REFUSED_POLICY` |
| Fewer than three validators or a threshold below two | `REFUSED_WEAK_VALIDATOR_QUORUM` |
| Learner identities sealed in advance | `REFUSED_PRESEALED_PARTICIPANTS` |
| `update_guards` differs from the reviewed profile | `REFUSED_HOLLOW_UPDATE_GUARDS` |
| A key is sealed without a key it depends on | `REFUSED_MISSING_CROSS_KEY_REQUIREMENT` |

Two keys are refused on every run when set to `True`: `run.failpoints` and `run.rendezvous_enabled`.

The same table is applied three times: by `prepare` (`enforce_prepare_policy`), by `finalize`
(`enforce_finalize_policy`) and by every trusted process at start
(`enforce_trusted_process_run_object_policy`). Launch flags have rows too. `enforce_command_flags` refuses
a `FORBIDDEN` flag with `REFUSED_FORBIDDEN_FLAG` and a `PROOF-ONLY` flag on a production run with
`REFUSED_PROOF_ONLY_FLAG`.

To read back what a sealed run object would be refused for:

```
python ops/launch/fine3/prodshape_ctl.py policy-readback --work-dir <work dir>
```

## Environment variables

The expert lane's settings are sealed: names of the form `MESH_EVL_*` are keys of a map inside the run
object, with policy rows under `expert_lane_env.`, and the owner host reads them from that map.

On a production run a trusted process refuses to start (`REFUSED_FORBIDDEN_ENV`) when its environment
holds one of a fixed list of variables set to a value that switches a defence off. The list is
`_PRODUCTION_REFUSED_ENV`; it includes `MESH_TRUNK_AUTH_REQUIRED=0`, `MESH_ADMISSION_STUB` and
`MESH_TRUNK_HOME_VERIFY_CSRC`. `MESH_TRUNK_AUTH_FILE` is refused when it points outside the work
directory.

Not every environment variable read by a trusted process is on that list. The root key pin itself may
be supplied through `MESH_ROOT_PUBKEY_HEX`, `MESH_ROOT_PUBKEY_PATH` or `MESH_TRUST_ROOT_SHA256`.

## See also

- [Admission and the run object](../concepts/admission-and-run-object.md)
- [Sealed keys reference](../reference/sealed-keys.md)
- [Refusal codes](../reference/refusal-codes.md)
- [Threat model](../security/threat-model.md)
