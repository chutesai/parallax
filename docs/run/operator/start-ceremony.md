# Start ceremony

The ordered start of a run in the reference two-host layout: one numbered step for each role, with the command and its readiness check. Read [production-shape.md](production-shape.md) and [host-layout.md](host-layout.md) first.

A step has succeeded only when its `wait` prints a line starting `READY`. `NOT_READY` with a non-zero exit means stop and read the log it names. Steps run on host A unless marked.

## Environment

Set these in every shell, on both hosts. The paths must be the same on both.

```bash
export REPO=/srv/parallax/repo WORK=/srv/parallax/work PIN_DIR=/srv/parallax/pins
export RUN_ENV=/srv/parallax/run.env
export PY=$REPO/.venv/bin/python ETCD=/usr/local/bin/etcd PXP2P=$REPO/pxp2p/target/release/pxp2p
export HOST_A=192.0.2.10 HOST_A_LAN=10.0.0.10 HOST_B=192.0.2.20 HOST_B_LAN=10.0.0.20
export SHAPE=fine3_p20_e96_k10_f7168 PORT_BASE=9600 PRODUCTION_FLAG=   # "--production" for a production run
export PYTHONPATH=$REPO PYTHONDONTWRITEBYTECODE=1
C="$PY $REPO/ops/launch/fine3/prodshape_ctl.py"; L="$PY -u $REPO/ops/launch/fine3/launch_common.py"
VALS="val-00 val-01 val-02"
cd $REPO
```

`PIN_DIR` and `RUN_ENV` must be outside `WORK`. Build the sidecar from the run's commit on both hosts (`cd pxp2p && cargo build --release`). On the host that will run the trunk homes, read the compression library identity; it is sealed in step 5:

```bash
ZSTD_LIB=$($PY -c 'from mesh.runtime.trunk_syncer import zblob; print(zblob.library_identity())')
```

## Steps

1. Keys. One directory per validator, then the two off-host key pairs. In production each key is made on its own host and only the public file comes here.

```bash
for v in $VALS; do $L init-validator --validator-id $v --validator-dir $WORK/validator_keys/$v; done
$C offhost-keys --out $WORK/offhost_keys
```

2. Template. `--tokens-per-step` is accumulation rows times microbatch rows times sequence length of one learner step. The three `--set` keys are required in production and absent from the defaults.

```bash
$C template --shape $SHAPE --out $WORK/template.json --port-base $PORT_BASE \
  --tokens-per-step 65536 --physical-inner-lr-ppm 300 --checkpoint-min-free-gib 80 --owner-host-slots 4 \
  --set relay_tier_policy.relay_session_recovery=true --set relay_tier_policy.authority_loss_exit_s=120 \
  --set update_guards.recorded_ledger=true
```

3. Prepare. One `--relay-hosts` address places all three relays on that host. The last line printed is `[prepare] STAGE_READY`.

```bash
$L prepare $PRODUCTION_FLAG --work-dir $WORK --template $WORK/template.json --stage-only --run-pki \
  --canon-root /srv/parallax/canon --val-dir /srv/parallax/val --mix-weights-json /srv/parallax/mix_weights.json \
  --cidx-cache-dir /srv/parallax/cidx --lr-schedule-json /srv/parallax/lr_schedule.json \
  --block-server-urls https://$HOST_A:9600,https://$HOST_B:9601 \
  --tls-san-ips $HOST_A,$HOST_A_LAN,$HOST_B,$HOST_B_LAN,127.0.0.1 \
  --validator-pubkey-json $WORK/validator_keys/val-00/val-00.pub.json \
  --validator-pubkey-json $WORK/validator_keys/val-01/val-01.pub.json \
  --validator-pubkey-json $WORK/validator_keys/val-02/val-02.pub.json \
  --open-admission-quorum 2 --open-admission-max-nodes 256 \
  --open-admission-class-limits spark-gb10-128=200,m5max-128=200 \
  --revocation-operator-pubkey $WORK/offhost_keys/revocation_operator.pub \
  --coordinator-pubkey $WORK/offhost_keys/admission_coordinator.pub \
  --relay-hosts $HOST_A --pxp2p $PXP2P
```

4. Control store. Three voters with mutual TLS. The command writes `etcd_info.json`.

```bash
$C start etcd --work-dir $WORK --etcd $ETCD --voter-host $HOST_A_LAN
$C wait etcd --work-dir $WORK --timeout-s 90
```

5. Finalize. It checks the launch policy and the outage wait, exports the model, and signs the run object. The last line is `[finalize] RUN_DIR_READY`. `relay_loss_wait_s` must be below `timing.T_rank` of the shape.

```bash
$L finalize $PRODUCTION_FLAG --work-dir $WORK --template $WORK/template.json --relay-ip $HOST_A \
  --accum-rows 16 --microbatch-rows 1 --rate-mib-s 50.0 --checkpoint-every-minutes 45 \
  --trunk-outage relay_loss_wait_s=3600,refused_completion_abandon_s=120,no_progress_exit_s=7200,generation_from_records=on \
  --view-handoff-budget-s 60 --trunk-publication-zstd-level 1 --trunk-publication-zstd-library "$ZSTD_LIB" \
  --trunk-offer-coding compact1 --owner-host-genesis-bank $WORK/owner_genesis_bank --pxp2p $PXP2P
$C policy-readback --work-dir $WORK
```

6. Pins. Copies the root public key outside the work tree and writes the public values (`ROOT_PIN`, `TRUST_ROOT_SHA256`, `TLS_CA_SHA256` and others) to the environment file. Then host B gets the pins, the file, and the files its roles read.

```bash
$C pins --work-dir $WORK --pin-dir $PIN_DIR --env-file $RUN_ENV && . $RUN_ENV
rsync -a $PIN_DIR/ $HOST_B:$PIN_DIR/ && rsync -a $RUN_ENV $HOST_B:$RUN_ENV
$C sync --work-dir $WORK --to $HOST_B:$WORK
```

7. Corpus servers. Origin on host A, replica on host B, then both checked from host A. `verify-canon-servers` fetches and verifies a block from each server the way a learner does.

```bash
$C start canon-origin --work-dir $WORK --pin-dir $PIN_DIR                       # host A
$C start canon-replica --work-dir $WORK --pin-dir $PIN_DIR --host-a $HOST_A     # host B
$C wait canon --work-dir $WORK --urls https://$HOST_A:9600,https://$HOST_B:9601 --timeout-s 120
$L verify-canon-servers --work-dir $WORK --root-pub $ROOT_PIN --urls https://$HOST_A:9600,https://$HOST_B:9601
```

8. Relays. The launcher supervises three relays and restarts one that exits. This command passes `--auto-resume`, which a production run object refuses; see the note below.

```bash
$C start relays --work-dir $WORK --pin-dir $PIN_DIR
$C wait relays --work-dir $WORK --timeout-s 240
```

9. Public parameters. The check fetches as a learner does, under both digests.

```bash
$C start public-params --work-dir $WORK --pin-dir $PIN_DIR --host-a $HOST_A
$C wait public-params --work-dir $WORK --url https://$HOST_A:9720 \
  --trust-root-sha256 $TRUST_ROOT_SHA256 --tls-ca-sha256 $TLS_CA_SHA256 --timeout-s 60
```

10. Admission signers, then the coordinator.

```bash
for v in $VALS; do $C start admission-signer:$v --work-dir $WORK --pin-dir $PIN_DIR; done
$C wait admission --work-dir $WORK --urls http://127.0.0.1:9701,http://127.0.0.1:9702,http://127.0.0.1:9703
$C start admission-coordinator --work-dir $WORK --pin-dir $PIN_DIR
$C wait admission --work-dir $WORK --urls http://127.0.0.1:9710
```

11. Ownership validators. Until learners join, each logs `OWNERSHIP_BLOCKS_FROZEN_ALARM` with `no_eligible_adopter`; that is expected here.

```bash
for v in $VALS; do $C start ownership-validator:$v --work-dir $WORK --pin-dir $PIN_DIR; done
$C wait ownership-validators --work-dir $WORK --timeout-s 90
```

12. Owner hosts. The host key, the three map assigners, then the host with four slot workers. Ready means an assigner published the map and every slot worker registered at a relay.

```bash
$C owner-host-key --work-dir $WORK
for v in $VALS; do $C start owner-assigner:$v --work-dir $WORK --pin-dir $PIN_DIR; done
$C start owner-host --work-dir $WORK --pin-dir $PIN_DIR
$C wait owner-hosts --work-dir $WORK --slots 4 --timeout-s 180
```

13. Trunk homes, on host B.

```bash
$C start trunk-homes --work-dir $WORK --pin-dir $PIN_DIR
$C wait trunk-homes --work-dir $WORK --timeout-s 300
```

14. Reference worker, on host B. With `spark` or `mlx` it starts and answers every request with `backend_not_implemented`.

```bash
$C start reference-worker --work-dir $WORK --pin-dir $PIN_DIR --reference-backend spark
$C wait reference-worker --work-dir $WORK --timeout-s 60
```

## After the ceremony

Give volunteers the public-parameters URL, `TRUST_ROOT_SHA256`, `TLS_CA_SHA256` and the coordinator URL; see [join.md](../volunteer/join.md). To check a learner from the trusted side:

```bash
$C wait learner --work-dir $WORK --learner-work /srv/parallax/learner --min-steps 12 --min-trunk-updates 6 --timeout-s 1500
$C summary --work-dir $WORK
```

## Notes

- Relays on a production run. `relays --auto-resume` is classed PROOF-ONLY in [production_policy.py](../../../mesh/control/production_policy.py) and `start relays` in [prodshape_ctl.py](../../../ops/launch/fine3/prodshape_ctl.py) always passes it. A switch to leave it out is not implemented. Re-entry on a production run uses `authorize-reentry`; see [day-two.md](day-two.md). The direct command is `$L relays --work-dir $WORK --root-pub $ROOT_PIN --supervise --duration-s 0`; `wait relays` expects the pid and log files that `start` writes.
- One-machine profile. Set all four addresses to `127.0.0.1`, use `SHAPE=fine3_p2_e8_k2_d128_cpu` and `--physical-inner-lr-ppm 50000`, and build the inputs first with `$C cpu-inputs --out /srv/parallax/inputs --shape $SHAPE --blocks-per-member 144`.
- `$C doc-commands` prints the exact command line `start` runs for each role.
- All flags are defined in `_build_arg_parser` of [launch_common.py](../../../ops/launch/fine3/launch_common.py) and `main` of prodshape_ctl.py.

## See also

- [production-shape.md](production-shape.md)
- [host-layout.md](host-layout.md)
- [day-two.md](day-two.md)
- [alarms.md](alarms.md)
- [Admission and the run object](../../concepts/admission-and-run-object.md)
