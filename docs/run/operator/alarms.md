# Alarms

The log lines and conditions an operator must act on, with the meaning and the action for each. Every token on this page is a literal string printed by the code linked beside it.

## Where the logs are

`prodshape_ctl.py start` writes one log per role in the work directory. A restart of a role replaces its log.

| Role | Log file under the work directory |
|---|---|
| Relay launcher, each relay | `relays_launcher.log`, `relay-<N>.log` |
| Trunk home launcher, each home | `trunk_homes_launcher.log`, `trunk-home-<N>.log` |
| Corpus servers | `canon_origin.log`, `canon_replica.log` |
| Admission | `admission_signer_<id>.log`, `admission_coordinator.log` |
| Ownership validators | `ownership_validator_<id>.log` |
| Owner host, each slot worker | `owner_host_0.log`, `owner_host_0/work/slot_<NNNN>.log` |
| Learner | `<learner work-dir>/volume/logs/` |

`prodshape_ctl.py summary --work-dir <work>` prints the counts used below in one pass.

## Relays and the control plane

| Line or condition | Meaning | Action |
|---|---|---|
| `RELAY_AUTHORITY_LOST peer=... cause=...` | A relay is alive without authority: its session lease is lost or its role proofs are refused. It refuses every caller. Printed at the start and every 30 s. | Wait for `RELAY_AUTHORITY_REGAINED`. If the cause persists, check that relay's connection to the control store. |
| `RELAY_AUTHORITY_LOST_EXIT` | The relay ended itself (exit code 3) after the sealed `authority_loss_exit_s`. | None if the launcher supervises it: look for `relay-<N> STARTED`. Otherwise start it. |
| `RELAY_SESSION_RECOVERY_NOT_DONE`, `RELAY_SESSION_RECOVERY_FAILED` | A relay could not take a new session lease. | Check the control store. Restart that relay if it does not recover before its exit bound. |
| `[relays] relay-<N> EXITED code=...` | One relay process ended. The launcher starts it again after a backoff. | Read `relay-<N>.log` when the same relay exits repeatedly. |
| `HEAD_STALE` on every control call | The signed control head is older than its bound. Expected for a short time after all relays restart (about 100 s in the one-machine proof run). | If it lasts: a re-entry record is needed. See [day-two.md](day-two.md). |
| `[relays] STALE_HEAD_UNDER_SERVING_RELAYS`, `STALE_HEAD_STILL_THERE` | The launcher sees a stale head while relays run. It will end and restart them if the head stays stale. | Watch for `STALE_HEAD_CLEARED`. If absent, treat as `HEAD_STALE` above. |
| `[relays] RESUME_SKIPPED no root seed`, `RESUME_REFUSED` | The launcher could not issue the re-entry record. | Run `authorize-reentry` with the operator key; see [day-two.md](day-two.md). |
| `ROLES ... <name>=DEAD` in the summary | A role's pid file names a process that no longer runs. | Read that role's log, then `restart` it. |

Source: [runtime.py](../../../mesh/runtime/backbone/dyn_relay/runtime.py), [relay_supervision.py](../../../ops/launch/fine3/relay_supervision.py).

## Trunk homes

| Line or condition | Meaning | Action |
|---|---|---|
| `TRUNK_GUARD_REFUSED fragment=... node=... reason=...` | A home's update guards refused one learner's offer. The reason names the guard. | A few from one node: that learner is faulty or hostile, and the guards handled it. Many nodes with `guard_physical_norm`: the sealed `physical_inner_lr_ppm` or `tokens_per_step` is wrong for the shape. That needs a new run. |
| `[trunk-home] home-<N> EXITED code=...` | One home ended. With `--supervise` it is started again from its durable state. | Read `trunk-home-<N>.log` if it repeats. |
| A home's status reports `"started": false` | The home has not finished starting. `wait trunk-homes` fails on it. | Read the home's log. Check that it reaches a relay. |

Source: `intake` in [syncer.py](../../../mesh/runtime/trunk_syncer/syncer.py).

## Corpus

| Line | Meaning | Action |
|---|---|---|
| `CANON_BLOCK_SUSPECT_UNVERIFIED` | Several learners reported a block as corrupt and the trusted side could not check it. No block was quarantined. | Verify that block on a trusted host. |
| `CANON_CORRUPTION_ALARM_QUARANTINED` | The trusted side verified a block as corrupt and quarantined it. | Repair or replace the stored block. Check the disk. |
| `CANON_QUARANTINE_CIRCUIT_BREAKER_TRIPPED ... action=HALT_GRANTS` | Too many quarantines in the window. All grants are stopped; learners idle. | Find the cause, then reset with the commands in [day-two.md](day-two.md). |
| `CANON_REPLICA_UPSTREAM_ERROR`, `CANON_REPLICA_BLOCK_VERIFY_FAILED` | The replica cannot fetch from the origin, or a fetched block fails its digest. | Check the origin and the path between the hosts. Run `verify-canon-servers`. |
| `CANON_SERVER_RESTART_LOOP_ALARM` | A supervised canon server restarts repeatedly. | Read the server log for `last_reason`. |

Source: [canon_authority_state.py](../../../mesh/data/canon_authority_state.py), [canon_server.py](../../../mesh/data/canon_server.py), [canon_supervisor.py](../../../mesh/data/canon_supervisor.py).

## Ownership and experts

| Line or condition | Meaning | Action |
|---|---|---|
| `OWNERSHIP_BLOCKS_FROZEN_ALARM ... "reason": "no_eligible_adopter"` | An ownership epoch left blocks frozen because no eligible learner could adopt them. | Expected before the first learners join. Later: more learners of an admitted class are needed. |
| `OWNER_SLOTS folds ...: 0` in the summary | No owner slot has folded learner evidence. No expert is being trained. | Check that the owner host was started with the sealed genesis bank and that slot workers print `READY relay=`. |
| `owner_slot_refusals` above 0 for a learner | The learner's expert lane registration is refused. | The learner tried to register under an expert slot held for owner hosts. Stop that learner and report it as a launch fault. |
| `RELORA_KEY_QUARANTINED ALARM key=...` | An expert key was quarantined on a learner or slot. The summary counts these per slot. | Read the `reason`. If the count keeps rising on one slot, read that slot's log and check its relay connection. |
| `EVL_QUARANTINE_ALARM` | A relay quarantined an expert version log row. | Read the `reason` and `err` fields; check the owner slot for that key. |
| `check-folds` prints `exact=False` or a `DIVERGENCE` line | A published expert version is not what the journalled evidence gives, or a learner holds parameters no fold explains. | Treat as an integrity incident. Keep the journals and the output file. Stop admitting learners until explained. |

Source: [ownership_validator.py](../../../mesh/control/ownership_validator.py), [prodshape_ctl.py](../../../ops/launch/fine3/prodshape_ctl.py), [federated_relora_resilience.py](../../../mesh/model/federated_relora_resilience.py), [server.py](../../../mesh/runtime/backbone/server.py).

## Learners, seen from the trusted side

| Condition | Meaning | Action |
|---|---|---|
| `RANK_FAILED` (code 37) in a learner's `supervisor_exit.json` | The learner's training process ended. Every `wait` that names the learner fails at once. | Read the learner's `rank0.log`. One learner: its own fault. Many at once: look for a grant refusal such as `REFUSED_CAPACITY` (for example when the stage's corpus is used up) or a relay outage. |
| Many learners report `CANON_GRANT_PERSISTENT_ERROR_ALARM` | Grant requests fail fleet-wide. | Check the relays and for a quarantine halt. |
| Joins fail with HTTP 429 or 503 past the retry budget | The admission coordinator or the signers are overloaded or down. | `wait admission` on each URL. Two of three signers must answer. |

## Refusals at role start

| Message | Meaning | Action |
|---|---|---|
| `REFUSED_MISSING_PINNED_ROOT_KEY`, `REFUSED_UNTRUSTED_ROOT_KEY_PATH` | The role has no root key pin, or the pin is inside the work tree. | Run `prodshape_ctl.py pins`; copy the pin directory to that host. |
| `REFUSED_ALREADY_RUNNING` | `start` found a live pid file. | Use `restart`. |
| `REFUSED_PROOF_ONLY_FLAG`, `REFUSED_PROOF_ONLY_KEY`, `REFUSED_MISSING_REQUIRED_KEY` | The command or run object breaks the production rule. The message names the flag or key. | Fix the template or command. See [production-shape.md](production-shape.md). |
| `VERSION_COHERENCE_FAILED` | `fleet_ctl.py status` found hosts or processes on different release stamps. | Stage and activate one release everywhere, then restart the stale processes. |

## See also

- [day-two.md](day-two.md)
- [Learner messages](../volunteer/messages.md)
- [Refusal codes](../../reference/refusal-codes.md)
- [Update guards and the independent checker](../../concepts/update-guards-and-checker.md)
- [Outages and takeover](../../concepts/outages-and-takeover.md)
