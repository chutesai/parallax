# Update guards and independent checkers

This page covers what the update guards check on a learner's offer and evidence, which layers act in a
running system and which do not, how the guard ledger is derived from signed records, and what the
independent checkers recompute.

## The sealed block

All guard parameters live in one sealed block, `update_guards`
([update_guards.py](../../mesh/control/update_guards.py)). When the block is absent or `enabled` is false,
`TrunkUpdateGuard.from_run_object` and `ExpertUpdateGuard.from_run_object` return `None` and no guard runs
([engine.py](../../mesh/guards/engine.py)). Ratios are sealed as integers in parts per million.

A production run must seal the block. The policy holds every key to the value of
`public_v2_production_policy()`, which is the named profile `public_v2` plus `recorded_ledger: True`. Ten
calibration keys may differ within reviewed ranges, among them `tokens_per_step`, `physical_inner_lr_ppm`
and the four norm priors (`UG_PRODUCTION_CALIBRATION_RANGES` in
[production_policy.py](../../mesh/control/production_policy.py)).

A production launch also requires a calibration record for the shape under
`ops/launch/fine3/guard_calibration/<shape>.json` (provisional records for `fine3_p20_e96_k10_f7168` and
`fine3_p2_e8_k2_d128_cpu` are checked in). Operators build new records from ended-run data with
[extract_run_records.py](../../scripts/extract_run_records.py) (or
[extract_kit_run_records.py](../../scripts/extract_kit_run_records.py) for the one-machine CPU kit) and
[derive_calibration.py](../../scripts/derive_calibration.py).

`legacy_trunk_home.guard_windows_live_only` is ALLOWED and sealed true by the production-shape template so
fragment checkpoints store only live pending and disputed duplicate-assignment windows.

Two further guard features live in the tree and stay **PROOF-ONLY** (refused in production): synchronous
small-cohort screening (`update_guards.small_cohort_reference_*`) and data-span spot auditing
(`update_guards.spot_data_span`, `update_guards.spot_audit_steps`, `update_guards.spot_continuation`).

## The layers

The code labels the contributor ledger layer 2, the loss probe layer 3 and duplicate assignment layer 4.
This page calls the checks on each single offer layer 1.

| Layer | What it checks | Where | Status |
|---|---|---|---|
| 1 | Each offer on arrival, and the cohort at the merge | [intake.py](../../mesh/guards/intake.py), [norm_tracker.py](../../mesh/guards/norm_tracker.py), [direction.py](../../mesh/guards/direction.py), [dedup.py](../../mesh/guards/dedup.py), [robust_agg.py](../../mesh/guards/robust_agg.py) | Live |
| 2 | Who contributed what to each round, and the consequences per identity | [ledger.py](../../mesh/guards/ledger.py), [reputation.py](../../mesh/guards/reputation.py), [recorded_ledger.py](../../mesh/guards/recorded_ledger.py) | Live |
| 3 | Whether a round's merged update improved a held-out objective | [loss_probe_service.py](../../mesh/guards/loss_probe_service.py) | Real backends not implemented |
| 4 | Whether two learners given the same block window sent matching updates | [duplicate_windows.py](../../mesh/guards/duplicate_windows.py), [math_validation.py](../../mesh/guards/math_validation.py) | Comparison live; the deciding recomputation is not implemented |

### Layer 1: checks on an offer

- Values: finite, inside the codec's range, below the per-element bound; the stated norm below its ceiling
  and consistent with the decoded norm.
- Physical bound: the norm of an offer may not exceed
  `safety x steps x inner learning rate x sqrt(parameters of the fragment)`
  (`physical_update_norm_bound`). The steps come from the cited grants, as
  `max(1, tokens // tokens_per_step)`.
- Sparsity: the number of sent values against the scheduled density, and index validity.
- Grants: with `require_grant_ids` the offer cites completed grants inside its signed part. The home takes
  tokens and steps from the grant authority's completed-grant record. A grant is cited at most once per
  fragment ([grant_citation.py](../../mesh/guards/grant_citation.py)).
- Running norm: the median and the median absolute deviation of recent offer norms per fragment and class,
  bounded above by a sealed prior. Offers far above the median are refused, accepted offers are clipped.
- Direction: cosine and sign agreement with the centre of the cohort. By default this lowers a weight and
  refuses nothing.
- Duplicates: exact and near-duplicate offers across identities.
- Staleness and caps: version lag, clock skew, submissions per round and per hour, and a cap on one
  identity's share of the cohort weight.

The trunk merge is a norm-clipped weighted mean. The trimmed mean and the coordinate median are refused for
the trunk in every run, because a successor home cannot rebuild a version they produced from the record
(`UNREPLAYABLE_TRUNK_AGGREGATION_MODES`).

A refused offer appears in the version record as `rejected:<reason>` and in the home's log as
`TRUNK_GUARD_REFUSED` with the reason, for example `guard_physical_norm`.

### Layer 2: ledger and reputation

The home records the accepted contributors of every merged round with their weights and clip scales. A new
identity starts at a reduced weight and reaches full weight after a sealed number of accepted rounds, and all
new identities together are capped to a share of the cohort. Counted refusals lead to a throttle, then a
temporary quarantine, then a signed revocation record. No single event throttles or revokes.

### Layer 3: loss probe

After a round the home asks the reference worker how much the merged update improved a fixed held-out
objective and compares the gain with a calibrated expected gain. With `loss_probe_expected_gain_ppm` at 0 the
probe is in calibration mode: it records gains and flags nothing. The production profile seals 0.

Not implemented: evaluation on a real model. Rollback of a published version after a flagged round is not
executed.

### Layer 4: duplicate assignment

The grant authority hands a sealed fraction of block windows to two learners without telling either. The home
compares the two contributions within a sealed tolerance. Agreement clears both. Disagreement asks the
reference worker to recompute the window. A comparison alone strikes nobody.

## The reference worker

The home writes requests into a spool directory (`--reference-spool`) and the reference worker answers them
([reference_queue.py](../../mesh/guards/reference_queue.py),
[reference_worker.py](../../mesh/guards/reference_worker.py)). The request kinds are `recompute_window`
(layer 4) and `loss_probe` (layer 3).

| Backend | State |
|---|---|
| `synthetic` | Implemented. The simulator's learner, with no model. |
| `native_cpu` | Implemented for the small CPU kit shape (`fine3_p2_e8_k2_d128_cpu`). Replays signed `data_span` offers across worker processes (`--workers N`) for small-cohort and window checks; `loss_probe` is not implemented for `native_cpu`. |
| `spark` | Not implemented. Every request is answered `backend_not_implemented`. |
| `mlx` | Not implemented. Every request is answered `backend_not_implemented`. |

With a `spark` or `mlx` backend the worker starts and answers, the home leaves each check open, and nobody is
struck. In a run on real GPU hardware layers 3 and 4 therefore catch nothing: an update that stays inside the
bounds of layers 1 and 2 is merged. `update_guards.small_cohort_reference_*` is PROOF-ONLY until GPU
reference backends exist and are calibrated on hardware rounds.

## The recorded ledger

With `update_guards.recorded_ledger` sealed, which production requires, the ledger has no input that is not
in a signed record ([recorded_ledger.py](../../mesh/guards/recorded_ledger.py)):

- Events. A committed record yields one event per identity: `r` for a counted refusal, `a` for an accepted
  offer in an `UPDATE` record. Retry refusals and quarantine refusals are not counted.
- Time. Every record carries the ledger time its home stamped on the round (`guard.t_ms`). All expiry uses
  this time.
- Frontier. Every record carries, per fragment, the newest version whose record the home's ledger held when
  the round was stamped (`guard.upto.<fragment>`).
- Rule. `read_ledger` computes the ramp position, the reputation factor and the quarantine state of an
  identity from the sealed policy, the events inside the frontier and the time.

The home and the checkers call the same `read_ledger`. A successor home rebuilds the ledger from the
records and the checkpoint it adopts.

## Independent checkers

| Checker | Recomputes | Shares no code with |
|---|---|---|
| [trunk_independent_oracle.py](../../scripts/trunk_independent_oracle.py) | Home signatures on records, contributor metadata against the learners' own submission logs, the merge, the outer step, the publication and the digest of every fragment version from genesis; with `update_guards` given, every guard decision | the home's merge, outer step, publish, install and syncer modules |
| [expert_fold_oracle.py](../../mesh/runtime/expert_fold_oracle.py) | Evidence signatures, the wire decode, contributor selection, the weighted merge, the ternary requantization and the state checksum of a fold | any module of `mesh.runtime`, `mesh.model`, `mesh.control`, or torch |
| [expert_owner_host_check.py](../../mesh/runtime/expert_owner_host_check.py) | Every fold of every expert from the first version, from the evidence the learners signed, compared with the parameters the learners decoded | the owner's fold, controller and codec |

Limits that the code states:

- `verify_fleet_independent` in the trunk checker loads fragment layouts with the simulator's layout module. The
  simulator calls it, and [check_run_trunk.py](../../ops/launch/fine3/check_run_trunk.py) runs it read-only
  against the work directory of a live run.
- `prodshape_ctl.py check-folds` recomputes owner host folds with the fold checker's functions from the
  sealed genesis bank and the owner slots' journals, and compares the result with the checksums the owner
  published and the learners hold. It takes the evidence bytes from the owner's journal and verifies no
  learner signature ([prodshape_ctl.py](../../ops/launch/fine3/prodshape_ctl.py)). `check_owner_host_folds`
  takes the evidence from records the learners signed.

## See also

- [training-round.md](training-round.md)
- [experts-and-owner-hosts.md](experts-and-owner-hosts.md)
- [admission-and-run-object.md](admission-and-run-object.md)
- [trunk-fragments-and-homes.md](trunk-fragments-and-homes.md)
