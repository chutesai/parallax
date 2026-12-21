# Deterministic merge

A trunk home's published fragment version can be recomputed from its signed record and the offers it
names. This note lists the rules in the code that make the result the same bits on another machine and
processor type, and the parts that are not covered.

## Why it matters

A fragment version record is signed by one trunk home. Three other parties rebuild that version: a home
that restarts and replays its records, a successor home that takes the fragment over, and an independent
checker. Each must reach the digest the record states. A sum whose last bits depend on thread count,
vector width or a numeric library would make an honest home look wrong.

## The merge

[merge.py](../../mesh/runtime/trunk_syncer/merge.py) merges one class of a cohort at a time.

- Offers are folded in ascending `node_id` order (`merge_class` sorts the envelopes before the fold).
- The fold is sequential in single precision. Each record carries the name of this rule in its
  `reduction` field, `sequential-fp32/sorted-node-id/topk-tiebreak-lowest-index`
  ([wire.py](../../mesh/runtime/trunk_syncer/wire.py), `REDUCTION`).
- Top-k selection breaks ties toward the lowest index. A weight majority over densities picks the lower
  density on a tie.
- A packet is bound to its envelope before it is used: fragment, version, class geometry and content
  id. A mismatch fails the round closed.

The native kernel ([trunk_merge.rs](../../mesh_native/src/trunk_merge.rs)) splits coordinates into
disjoint ranges across threads. Inside a range it folds offers in the same `0..K` order with a separate
multiply and add, without fused multiply-add. The order of operations on one coordinate is the same for
every thread count.

## Scalars: `outer_arithmetic`

The outer step uses norms and dot products of whole fragments. With the sealed key
`legacy_trunk_home.outer_arithmetic = 1` every such scalar comes from `f64_norm`, `f64_sum` and
`f64_dot` in [merge.py](../../mesh/runtime/trunk_syncer/merge.py). The values are converted to double
precision, multiplied element by element, and added by NumPy's pairwise sum over one contiguous array.
No BLAS routine and no tensor-library reduction is involved.

Without the key (value 0) those scalars come from single precision library reductions, and the code
comment in `SyncerConfig` states that their last bits depend on processor type, vector width, thread
count and library version.

A production run must seal the value 1; the policy row is `REQUIRED`
([production_policy.py](../../mesh/control/production_policy.py)). The value is written into each version
record, and a replay reads it from the record.

The direction guard follows the same rule: `fixed_order_gram` in
[direction.py](../../mesh/guards/direction.py) computes the cohort Gram matrix entry by entry in double
precision.

## Publication

[publish.py](../../mesh/runtime/trunk_syncer/publish.py) encodes the outer update as one dense 4-bit blob
per fragment version and installs it into the bf16 published state. The record carries the digest of
the state after the install.

| Form | Sealed key | Arithmetic |
|---|---|---|
| Standard blob | none | Block scale is the absolute maximum divided by 7; values are rounded and clamped to -7..7. |
| Exact delta | `exact_publication` | Wrapping 16-bit difference of bf16 bit patterns. A pure function of the two states ([exact_delta.py](../../mesh/runtime/trunk_syncer/exact_delta.py)). |
| Grid | `publication_grid` | Integer operations on bit patterns and exact scaling by powers of two ([pub_grid.py](../../mesh/runtime/trunk_syncer/pub_grid.py)). PROOF-ONLY. |
| Additive | `publication_additive` | One binary32 addition per value, then bf16 rounding on the bit pattern ([pub_additive.py](../../mesh/runtime/trunk_syncer/pub_additive.py)). PROOF-ONLY. |
| zstd container | `publication_zstd_level` | See below. |

The zstd container is the exception. Compressed bytes differ between library versions, so a replay does
not rebuild the container. The record carries the content id of the blob inside it, and the replay
compares the blob it rebuilds with that id ([zblob.py](../../mesh/runtime/trunk_syncer/zblob.py)). A
production run that seals a zstd level must also seal `publication_zstd_library`, or it is refused with
`REFUSED_UNPINNED_ZSTD_LIBRARY`.

## Aggregation modes that cannot be replayed

A guarded round is rebuilt from the clip scales and weights written in its record. The coordinate-wise
trimmed mean and median are not a weighted sum of the offers and leave nothing to write down.
[update_guards.py](../../mesh/control/update_guards.py) lists them in
`UNREPLAYABLE_TRUNK_AGGREGATION_MODES` and refuses them as the trunk `aggregation_mode` of any run.

## The independent checkers

[trunk_independent_oracle.py](../../scripts/trunk_independent_oracle.py) exposes
`verify_fleet_independent`. It imports nothing from the home's merge, outer step, publication, install
or syncer modules. Given the genesis fragment states, the sealed policy, the records and the offers, it:

1. verifies the home's signature on every record against the sealed `home_pubkeys`;
2. decodes the offer packets and repeats the merge in sorted node-id order in single precision;
3. repeats the outer step, with the fixed-order sums when the policy seals `outer_arithmetic`;
4. repeats the publication and the bf16 install, and compares the fragment digest with the record's.

A second checker with its own model of the update guards is in
[independent_oracle.py](../../mesh/participant/backends/synthetic/independent_oracle.py). Both read
the guard ledger through the same `read_ledger` function the home uses when `recorded_ledger` is sealed
([recorded_ledger.py](../../mesh/guards/recorded_ledger.py)).

## Not covered

- The simulator ([runner.py](../../mesh/sim/runner.py)) calls the checkers as library functions. For a live
  run, [check_run_trunk.py](../../ops/launch/fine3/check_run_trunk.py) runs the trunk checker read-only over
  the run's work directory.
- Both checkers load fragment layouts through the synthetic backend's layout module
  ([layout.py](../../mesh/participant/backends/synthetic/layout.py)).
- A file of fixed test vectors to compare digests across hosts is not in this tree. The docstring of
  `pub_grid.py` names a script that writes one; the script is not included.
- A run that leaves `outer_arithmetic` out is reproducible only on one processor family.
- Expert folds are a separate path. See [Ownership epochs](ownership-epochs.md) and
  [expert_fold_oracle.py](../../mesh/runtime/expert_fold_oracle.py).

## See also

- [Trunk fragments and homes](../concepts/trunk-fragments-and-homes.md)
- [Update guards and the independent checker](../concepts/update-guards-and-checker.md)
- [Wire formats](../reference/wire-formats.md)
- [Threat model](../security/threat-model.md)
