# The production shape

What "the production shape" means: the sealed blocks a production run must carry, how a proof run differs from a production run, the two profiles of the start procedure, and what has and has not been run.

## Definition

A run has the production shape when its run object seals every key that [production_policy.py](../../../mesh/control/production_policy.py) classes REQUIRED and none that it classes PROOF-ONLY or FORBIDDEN. `enforce_run_object_policy` applies the table to the sealed run object. The role commands of [launch_common.py](../../../ops/launch/fine3/launch_common.py) apply it again at every start through `verify_and_enforce_run_object_file`, against a root public key pinned outside the work tree.

## Sealed blocks production requires

| Block | What must be sealed |
|---|---|
| `open_admission` | enabled, at least 3 validators, quorum threshold at least 2, revocation operator keys, coordinator keys |
| `validator_quorum` | threshold and validator keys |
| `transport_security` | `tls_required`, `run_ca_sha256`, `mtls_control` |
| `update_guards` | every key equal to the reviewed profile `public_v2_production_policy()`, including `recorded_ledger: true`; ten calibration keys may vary inside fixed ranges |
| `relay_tier_policy` | `relay_count`, `classed_admission`, `relay_session_recovery: true`, `authority_loss_exit_s` in 30 to 86400 |
| `ownership_epochs` | `enabled` |
| `canon_corpus` | manifest digests, `https://` block server URLs, `corrupt_quarantine_threshold` of at least 2 |
| `legacy_trunk_home` | `checkpoint_free: true`, home keys, `relay_egress_budget` with `refuse`, `outer_arithmetic`, the four relay intake caps, `expert_lane_config` |
| `legacy_trunk_home.outage` | `generation_from_records` |
| expert lane profile | Poll caller check, open-fleet sparse fold, trusted owner hosting, owner host slots, the digest of the owner slots' genesis bank |
| top level | `data_source: canon_server`, `trunk_authority: legacy_home`, `native_lr_schedule`, `credential_validity`, `state_paging`, `max_nodes`, `production_launch: true` |

`prodshape_ctl.py template` writes a template with these blocks on top of a shape's own template (`build_template` in [prodshape_ctl.py](../../../ops/launch/fine3/prodshape_ctl.py)), also sealing `legacy_trunk_home.guard_windows_live_only`, `outage.heads_orphan_import` and `outage.heads_journal_resume` (all ALLOWED). Three required keys are not in its defaults and are added with `--set`; `finalize` seals the outage map and the genesis bank digest. [start-ceremony.md](start-ceremony.md) shows the commands.

Optional production blocks (ALLOWED): `relay_tier_policy.store_recovery` (non-voting standby and operator-signed restore when voters share one host), `relay_tier_policy.wide_area` (cross-region link timers; `wide_area.grant_queue_ms` and `wide_area.anchor_reads_together` stay PROOF-ONLY) and `expert_lane_env.MESH_EVL_OWNER_HOST_REPLICA=1` with `MESH_EVL_OWNER_HOST_REPLICA_CKPT_EVERY=0` (standby owner-host journal replication).

Production runs require `--checkpoint-free` during template creation and finalization. Omit local checkpoint schedules. Policy allows `template.join_transport`, `relay_tier_policy.relay_capacity`, `legacy_trunk_home.publication_additive`, `update_guards.small_cohort_reference_*` and `update_guards.spot_data_span`.

Keys a production run may not seal include `scale_profile`, `native_kernels`, `update_guards.spot_validation`, `run.attestation`, `run.learner_protection` and the `cpu_*` blocks (all PROOF-ONLY), and `failpoints` and `rendezvous_enabled` (FORBIDDEN for every run).

## Proof run and production run

The commands are the same. The difference is one flag.

| | Proof run | Production run |
|---|---|---|
| Flag on `prepare` and `finalize` | none | `--production` |
| Marker in the run object | `proof_run: true` | `production_launch: true` |
| Run mode in the genesis | `proof` | `production` |
| Shape | any registered shape | a shape `is_production_launch_eligible` accepts |
| Policy table | forbidden keys refused | fully enforced |

A run object cannot carry both markers (`mark_proof_run`). The run mode is bound into the genesis identifier, so a role cannot be pointed at a proof genesis and told it is production (`genesis_run_mode`).

The small shapes `fine3_p2_e8_k2_d128_cpu` and `fine3_p2_e8_k2_f1024` are not production-eligible. `prepare --production` refuses them with `REFUSED_POLICY`.

To see how a sealed run object stands against the production rule:

```bash
python ops/launch/fine3/prodshape_ctl.py policy-readback --work-dir /srv/parallax/work
```

A production run prints no refusal. A proof run of the production shape prints exactly one, for its proof marker. Any other refusal means the run object is not the production shape.

## Two profiles

The start procedure has two profiles. They use the same commands with different values.

| | Two-host | One-machine |
|---|---|---|
| Machines | two NVIDIA GB10 hosts | one machine, CPU only |
| Shape | `fine3_p20_e96_k10_f7168` | `fine3_p2_e8_k2_d128_cpu` |
| Corpus | the real corpus | built by `prodshape_ctl.py cpu-inputs` |
| `physical_inner_lr_ppm` | 300 | 50000 |
| Run mode possible | proof or production | proof only |

On the small shape a trunk fragment has few parameters and honest offers exceed the physical norm bound at 300, so the one-machine profile seals 50000, the top of the production range.

## What has and has not been run

- A production run has not been started with this procedure. `finalize --production` exports the model of a production-eligible shape, which needs a GB10.
- The one-machine profile has been run from clean directories as a proof run: every role started, two learners trained, most trusted roles were restarted under them, and the folds were checked.
- The two-host values come from hardware runs that used other command lines. This procedure has never been executed in the two-host profile.
- No run on hardware has sealed `update_guards.recorded_ledger`.
- Nothing in this procedure has been run at the full launch shape or with hostile learners.

## Known gaps in the shape

- Update guard layers 3 and 4 check nothing on real GPU hardware. The reference worker's `spark` and `mlx` back ends answer `backend_not_implemented` ([reference_worker.py](../../../mesh/guards/reference_worker.py)); `native_cpu` runs only on the small CPU kit shape. The loss probe is sealed in calibration mode (`loss_probe_expected_gain_ppm: 0`): it records and flags nobody.
- `learner_tier` is REQUIRED. The fleet has not been shown at 1,000 learners on hardware.
- The admission signers and the admission coordinator listen in plain HTTP.
- `relays --auto-resume` is PROOF-ONLY. After a full relay outage a production run re-enters with `authorize-reentry` and the operator key; see [day-two.md](day-two.md).
- A production run of a shape needs a guard calibration record for that shape under `ops/launch/fine3/guard_calibration/<shape>.json` (provisional records ship for the two reference shapes; new ones are built with [derive_calibration.py](../../../scripts/derive_calibration.py)). Without one, `prepare` and `finalize` stop with `REFUSED_NO_GUARD_CALIBRATION_RECORD` ([production_policy.py](../../../mesh/control/production_policy.py)).
- `check-folds` takes the evidence bytes from the owner slots' journals. It compares them with no record signed by a learner. See [day-two.md](day-two.md).

## See also

- [start-ceremony.md](start-ceremony.md)
- [host-layout.md](host-layout.md)
- [Sealed run and policy](../../design/sealed-run-and-policy.md)
- [Sealed keys reference](../../reference/sealed-keys.md)
- [Update guards and the independent checker](../../concepts/update-guards-and-checker.md)
