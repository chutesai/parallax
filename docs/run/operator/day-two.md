# Day two

Operating a running fleet: restarting each role, stopping, upgrading, checking folds, reading back the policy, handling a corpus quarantine halt and revoking a learner. The commands use the shell variables of [start-ceremony.md](start-ceremony.md) (`$C` is `prodshape_ctl.py`, `$L` is `launch_common.py`).

## Restart a role

`restart <role>` ends the role by the pid in its pid file, with its children, and runs the same command line as `start`. It takes the same flags. Run the role's `wait` afterwards; `restart` does not wait. Role state is on disk.

`start` opens the role's log file for writing, so a restart replaces the previous log. Copy the log first if you need it.

| Role | Restart, on its host | Then | Note |
|---|---|---|---|
| Corpus origin | `restart canon-origin` | `wait canon` | Learners read from the replica meanwhile. |
| Corpus replica | `restart canon-replica --host-a $HOST_A` | `wait canon`, then `verify-canon-servers` | |
| Relays | `restart relays` | `wait relays` | Restarts the launcher and all three relays. The launcher restarts a single relay that exits by itself. |
| Public parameters | `restart public-params --host-a $HOST_A` | `wait public-params` | |
| Admission signer | `restart admission-signer:val-01` | `wait admission` | Admission needs two of three signers. |
| Admission coordinator | `restart admission-coordinator` | `wait admission` | A joining learner retries on 429 and 503. A refused connection ends its join command. |
| Ownership validator | `restart ownership-validator:val-01` | `wait ownership-validators` | |
| Owner map assigner | `restart owner-assigner:val-01` | `wait owner-hosts` | |
| Owner host | `restart owner-host` | `wait owner-hosts --ready-count 2` | Slot logs are appended; raise `--ready-count` by one per restart. |
| Trunk homes | `restart trunk-homes` | `wait trunk-homes` | Each home resumes from its newest checkpoint (`--resume auto`). |
| Reference worker | `restart reference-worker --reference-backend spark` | `wait reference-worker` | Use `--reference-backend native_cpu` on the small CPU kit shape; `spark` and `mlx` answer `backend_not_implemented`. |
| Learner | its join command, same `--work-dir` | `wait learner --more-steps 6` | See [stop.md](../volunteer/stop.md). |

Every `restart` also needs `--work-dir $WORK --pin-dir $PIN_DIR`. A role restarted without the pin refuses to start.

The control store is not covered. `restart etcd` runs the start command line, which does not pass `launch_common.py etcd --resume`. Losing one of three voters is survived without action.

After restarts, confirm that learners still train:

```bash
$C wait learner --work-dir $WORK --learner-work /srv/parallax/learner --more-steps 6 --timeout-s 1200
$C summary --work-dir $WORK
```

In the summary every name after `ROLES` must say `alive`.

## After every relay was down

When all relays of the host were away, the signed control head is stale when they return, and every control call is refused with `HEAD_STALE` until a re-entry record takes effect. The record is signed with the run's root seed. It names one head and expires.

- Proof run: `relays --auto-resume` issues the record when `keys/root.seed` is in the work tree. The launcher logs `[relays] RESUME_AUTHORIZED`. Without the seed it logs `RESUME_SKIPPED`.
- Production run: the `--auto-resume` flag is refused.
- With `relay_tier_policy.blackout_reentry` sealed, the operator runs `launch_common.py authorize-reentry --work-dir $WORK --operator-key <file> --root-pub $ROOT_PIN`. The key file holds the operator key sealed in `legacy_trunk_home.halt_resume_pubkey`; the root seed is not needed. No production run has re-entered this way on hardware.

## Store recovery

When all three control store voters run on one host and that host is lost, a run that sealed `relay_tier_policy.store_recovery` (ALLOWED; see [outages-and-takeover.md](../../concepts/outages-and-takeover.md)) recovers from its non-voting standby member on a second host. The voters' peer addresses must be hostnames that can be repointed to the replacement host.

```bash
# While the cluster is running: register and monitor the non-voting standby
$PY ops/launch/fine3/store_replica.py add --endpoints $ETCD_EPS --peer-url https://$STANDBY_HOST:2380
$PY ops/launch/fine3/store_replica.py status --endpoints $ETCD_EPS --replica-url https://$STANDBY_HOST:2379

# After the voters' host is lost: rebuild three voter data dirs from the standby's database
$PY ops/launch/fine3/store_replica.py restore --etcdctl $ETCDCTL --from $STANDBY_DATA_DIR \
  --token $CLUSTER_TOKEN --voter v0=https://v0.example:2380=$V0_DIR \
  --voter v1=https://v1.example:2380=$V1_DIR --voter v2=https://v2.example:2380=$V2_DIR

# Start the restored voters privately, mark pending, then expose them and authorize with the operator key
$PY -m mesh.control.store_recovery mark --run-dir $WORK/run --etcd-endpoints $PRIVATE_EPS \
  --content-revision $CONTENT_REV --bump-revision $BUMP_REV
$PY -m mesh.control.store_recovery authorize --run-dir $WORK/run --etcd-endpoints $ETCD_EPS \
  --operator-key /secure/halt_resume_operator.seed
$PY -m mesh.control.store_recovery log --run-dir $WORK/run --etcd-endpoints $ETCD_EPS
```

`authorize` uses the operator key sealed in `legacy_trunk_home.halt_resume_pubkey`, never the root key, and is bounded by `store_recovery.max_lost_heads`. Every revocation published inside the lost window must be issued again by the operator after recovery. Store recovery has been tested at 256 simulated learners with emulated regions and has not been rehearsed on real multi-host links.

## Guard calibration records

A production launch checks `ops/launch/fine3/guard_calibration/<shape>.json` before sealing `update_guards`. Provisional records for `fine3_p20_e96_k10_f7168` and `fine3_p2_e8_k2_d128_cpu` ship in the repository. To derive a record from an ended run:

```bash
$PY scripts/extract_run_records.py $ENDED_RUN $CHECK_DIR $LEARNER_DIR > records.json
$PY scripts/derive_calibration.py records.json $SHAPE derivation.json \
  ops/launch/fine3/guard_calibration/$SHAPE.json --scope provisional
```

For a one-machine CPU kit run, use [extract_kit_run_records.py](../../../scripts/extract_kit_run_records.py) and `derive_calibration.py --kit`. For loss-probe calibration, see [calibrate_loss_probe.py](../../../scripts/calibrate_loss_probe.py).

## Stop

```bash
$C stop --work-dir $WORK --all                    # every role with a pid file; the control store last
$C stop --work-dir $WORK relays trunk_homes       # named roles; names are pid file names without .pid
```

Stop learners before the trusted roles. Each process gets SIGTERM, then SIGKILL after 5 seconds.

## Upgrades

`prodshape_ctl.py` has no upgrade command. It runs each role from the checkout it is invoked from.

[fleet_ctl.py](../../../ops/launch/fine3/fleet_ctl.py) works from an inventory file and has these subcommands: `plan`, `prepare`, `distribute`, `start`, `stop`, `restart`, `status`, `upgrade`.

```bash
F="$PY -m ops.launch.fine3.fleet_ctl --inventory fleet.json"
$F upgrade --dist-dir /srv/parallax/dist --label v2 --stage-only
$F status --expected-stamp <stamp> --require-alive
$F restart --host host-a --role relay
```

- `upgrade` builds a stamped release, copies it to every trusted host of the inventory over plain `scp`, verifies it there, and switches the `current_release` link unless `--stage-only` is given. It restarts nothing.
- `restart`, `start` and `stop` act on services recorded under `<work_dir>/services/` on each host, by exact pid.
- `status` compares the stamp on disk with the stamp of each live process and fails on a mismatch.

Limits: no `fleet_ctl.py` subcommand records a service, so roles started with `prodshape_ctl.py` are not managed by it. The functions for a relay roll order and a head gate exist in the file; the `upgrade` subcommand does not call them. A rolling upgrade command is not implemented.

## Check folds

```bash
$C check-folds --work-dir $WORK --learner-work /srv/parallax/learner --out $WORK/check_folds.json
```

It recomputes every fold in the owner slots' journals from the sealed genesis bank with [expert_fold_oracle.py](../../../mesh/runtime/expert_fold_oracle.py), then compares the result with the checksum the owner published and with the checksum each named learner holds for each version it installed. Exit 0 and `exact=True` only when every comparison matches and there was something to compare.

It shows that the owner's arithmetic and starting point are right and that learners hold the recomputed versions. It does not show that a learner sent the rows: the evidence bytes are the journal's, and no learner signature is verified. The owner host must run with `--journal-history keep`, which `start owner-host` passes.

## Policy read-back

```bash
$C policy-readback --work-dir $WORK
```

Prints the run mode, each refusal the production rule gives the sealed run object, and which blocks are sealed. See [production-shape.md](production-shape.md) for the expected result.

## Corpus quarantine

A corpus block that the trusted side verifies as corrupt is quarantined. By default more than 5 quarantines inside one hour stop all grants (`DEFAULT_MAX_QUARANTINES_IN_WINDOW` and `DEFAULT_QUARANTINE_WINDOW_MS` in [canon_authority_state.py](../../../mesh/data/canon_authority_state.py)). Run these on the host with the work tree:

```bash
$L canon-quarantine-status --work-dir $WORK
$L auto-reset-canon-quarantine-halt --work-dir $WORK --urls https://$HOST_A:9600,https://$HOST_B:9601
$L reset-canon-quarantine-halt --work-dir $WORK --operator <who> --reason <why>
```

- `auto-reset` clears the halt only when a full quiet window has passed and a verified block fetch from the servers succeeds.
- `reset` clears it on the operator's word and logs the operator and reason. `--clear-quarantined` also releases the quarantined blocks; use it only after the stored blocks are repaired.
- Both exit 2 when the reset was not applied.

## Revoke a learner

```bash
$L revoke --work-dir $WORK --coordinator-url http://127.0.0.1:9710 \
  --operator-seed-file /secure/revocation_operator.seed --participant-id <id> --reason <text>
```

The seed is the revocation operator key whose public half was sealed at `prepare`.

## Other fleet commands

`$L fleet ...` runs [fleet_ops.py](../../../ops/launch/fine3/fleet_ops.py): `status`, `relay admit|retire|move|seat`, `voter replace`, `validator rotate`, `bootstrap publish`. Each changing command has `--dry-run`. `relay seat`, `validator rotate` and `bootstrap publish` depend on sealed keys the policy table classes PROOF-ONLY.

## See also

- [alarms.md](alarms.md)
- [start-ceremony.md](start-ceremony.md)
- [Outages and takeover](../../concepts/outages-and-takeover.md)
- [Experts and owner hosts](../../concepts/experts-and-owner-hosts.md)
- [CLI reference](../../reference/cli.md)
