# Outages and takeover

This page covers what happens when a relay, a trunk home, the control store or an expert owner host is lost,
which sealed keys govern the behaviour, and how a run resumes after every relay was away.

## Sealed outage keys

The map `legacy_trunk_home.outage` selects how every learner lives through an outage
([trunk_outage.py](../../mesh/control/trunk_outage.py)). A run that does not seal a key behaves as if the
key did not exist. Values are integers. The production bounds are in
[production_policy.py](../../mesh/control/production_policy.py).

| Key | Schema range | Production | Effect |
|---|---|---|---|
| `relay_loss_wait_s` | 60 to 86400 | ALLOWED | A learner without a usable head holds its training step and asks again for this long before it gives up. Must be below `timing.T_rank`. |
| `refused_completion_abandon_s` | 0 to 86400 | ALLOWED, 10 to 900 | A grant completion the grant authority has refused for this long is given up with its range, and the learner asks for a new grant. |
| `no_progress_exit_s` | 60 to 86400 | ALLOWED, 300 to 21600, above `relay_loss_wait_s` | A training process that has completed no step for this long prints `LEARNER_NO_PROGRESS_EXIT` and exits non-zero. Its keeper starts it again. |
| `generation_from_records` | boolean | REQUIRED | A learner takes each fragment's offer generation from the homes' signed records. |
| `heads_orphan_import` | boolean | ALLOWED | A newly elected heads leader imports an uncommitted orphan head instead of stalling behind a killed leader. |
| `heads_journal_resume` | boolean | ALLOWED | A heads leader resumes from its journal when leadership changes mid-publication; sealed true by the production-shape template along with `heads_orphan_import`. |

`finalize` seals the map from one flag, for example:

```
--trunk-outage "relay_loss_wait_s=3600,refused_completion_abandon_s=120,no_progress_exit_s=7200,generation_from_records=on"
```

The same map holds further keys, among them the learner alarm keys `stall_alarm_s`, `unmerged_alarm_s` and
`max_local_steps` and relay-side keys for the publication of the control head. `trunk_outage.py` documents
each.

## A relay is lost

```mermaid
flowchart TD
  A[Relay cut off from the control store] --> B[Its 30 s session lease lapses]
  B --> C[RELAY_AUTHORITY_LOST logged, relay refuses every caller]
  C --> D{New lease taken within authority_loss_exit_s}
  D -->|yes| E[RELAY_AUTHORITY_REGAINED]
  D -->|no| F[RELAY_AUTHORITY_LOST_EXIT, exit code 3]
  F --> G[Supervision starts the relay again with a new session]
```

Two keys of `relay_tier_policy` are REQUIRED in a production run
([runtime.py](../../mesh/runtime/backbone/dyn_relay/runtime.py)):

- `relay_session_recovery`. A relay's authority hangs on one 30 s lease that only its own process renews. A
  running relay whose lease lapsed takes a new one, the same way it would after a restart
  (`_recover_relay_session_if_lost`).
- `authority_loss_exit_s`, 30 to 86400. A relay that is alive without authority logs `RELAY_AUTHORITY_LOST`
  when that begins and every 30 s. If it has not regained authority within the sealed time it logs
  `RELAY_AUTHORITY_LOST_EXIT` and ends its process with exit code 3 (`_authority_watch`). A relay without
  authority serves nothing in the meantime.

Started with `relays --supervise`, the launcher starts an exited relay again, alone, after a backoff, and
does not signal the others ([relay_supervision.py](../../ops/launch/fine3/relay_supervision.py)).

On the learner, `relay_loss_wait_s` covers the gap. A learner whose supervisor holds no usable head, because
every relay is unreachable or the relays are back and still catching up, keeps asking for that long. While a
canon server is unreachable the learner retries in the background and keeps its grants
([canon_stream.py](../../mesh/data/canon_stream.py)).

## All relays were away: blackout resume

When every relay was away longer than `timing.T_stale`, the last committed control head is stale and the
relays' session leases have expired. No relay can then publish the next head on its own.
[blackout_resume.py](../../mesh/control/blackout_resume.py) defines a re-entry record for this case:

- It is signed by the root key only and stored under an active control store lease.
- It names the exact committed head by sequence number, content id, digest and timestamp.
- It expires. The lifetime is at most 10 minutes.
- It authorizes the head election and the single next head. Once the head advances, the record no longer
  matches and is spent.
- A relay accepts it only when the named head is really stale, the relay's own persisted head floor is not
  above the named sequence, and the relay is an active, unfenced voter with a live session lease.

`relays --supervise --auto-resume` issues the record from the launcher when no relay of the host runs and the
head is stale. This needs the root seed on that host. The flag's policy row is PROOF-ONLY, so it is refused
for a production run object. With `relay_tier_policy.blackout_reentry` sealed, `launch_common.py authorize-reentry`
authorizes the re-entry with the operator key sealed in `legacy_trunk_home.halt_resume_pubkey`, without the root
seed.

## A trunk home is lost

A home that exits is started again from its durable state. With `trunk-home --supervise` the launcher does
this for one home alone after a backoff. On start with `--resume auto` the home resumes from its newest
checkpoint and replays the records and retained offers after it. It presents its lease again: a claim from
the same holder id is granted at the same term, so a restarted home resumes at once. A lease that expired is
granted at the next term. See [trunk-fragments-and-homes.md](trunk-fragments-and-homes.md).

While a home is away its fragments publish no versions and learners keep training. What a learner does when a
home returns under a new term is selected by sealed keys:

- `generation_from_records`, REQUIRED. A record that names the learner's own offer at a generation the
  process does not know, or that refuses its offer as `stale_generation`, moves the learner past that
  generation. Without the key a learner restored from a checkpoint older than a term change has every offer
  refused while its health says `ok`. With it, a fragment whose last three offers were refused shows in the
  health as `offers_refused`.
- `rebuild_stale_offers_s`, ALLOWED. An offer still unanswered when its home has returned under a new term is
  withdrawn and built again against the current head with a new signature.
- `stall_alarm_s`, ALLOWED. A fragment without a committed record for this long is stalled. All fragments
  stalled is a trunk outage: an alarm line and a health state.

### Takeover by another home

Moving a fragment to a different home is selected by `legacy_trunk_home.dynamic_homes`, which is PROOF-ONLY.
Granting terms by the validator quorum is selected by `legacy_trunk_home.signed_terms`, which is ALLOWED.
In a production run the
home map is static: a lost home is restarted with its state directory and key, and no other home takes its
fragments.

Trunk aggregation modes whose result cannot be rebuilt from the record are FORBIDDEN in every run, so a
restarted home can replay every version from its records.

## The control store is lost

The grant authority, admission records, relay sessions and the owner host map live in the control store.
While a relay cannot reach it the relay's session lease lapses and the relay follows the path in the diagram
above. A learner whose grant completion is refused because its range was taken back gives the range up after
`refused_completion_abandon_s` and asks for a new grant.

When all three voters sit on one host, losing that host takes the store down. Sealing
`relay_tier_policy.store_recovery` (`v`, `standby_peer_urls`, `max_lost_heads`; ALLOWED, and checked by the
launch checklist when voters share a host) lets the run keep one non-voting standby member on another host
and recover the store from it ([store_recovery.py](../../mesh/control/store_recovery.py)):

1. While the cluster runs, the heads leader exempts the sealed non-voting standby from the certified-voter
   check. Promoting the standby to a voter is refused.
2. After the voters' host is lost, [store_replica.py](../../ops/launch/fine3/store_replica.py) builds three
   new voter data directories from the standby's database under the original member names, peer names and
   cluster token so the cluster id stays unchanged.
3. While only the restore tool can reach the restored voters, `python -m mesh.control.store_recovery mark`
   writes `store-restore/pending` and raises the revision past what the fleet may have seen. While that row
   exists, no head is published and no automatic re-entry runs.
4. Once the voters are up, the operator signs one restore statement with the operator key sealed in
   `legacy_trunk_home.halt_resume_pubkey` (never the root key) via
   `python -m mesh.control.store_recovery authorize`. The statement bounds lost heads to `max_lost_heads`,
   burns one sequence number so publication resumes at `last_lost_head_seq + 2`, and is accepted once per
   holder. Any revocation issued inside the lost window must be issued again by the operator.

Store recovery has been exercised at 256 simulated learners with emulated regions, not on real multi-host
links. The deployment kit does not yet plan the standby member or place the three control relays on three
separate hosts.

For cross-region links, `relay_tier_policy.wide_area` and 15 of its sub-keys are ALLOWED.
The two store-lane sub-keys (`wide_area.grant_queue_ms` and `wide_area.anchor_reads_together`) stay PROOF-ONLY.

## An expert owner host is lost

The host's liveness record is attached to a control store lease and disappears when the host stops renewing
it. Each validator's assigner then proposes a map that moves the host's slots to a live allowed host, with
each moved slot's term raised by one, and the map takes effect once the sealed threshold of validators has
signed it ([expert_owner_hosts.py](../../mesh/runtime/expert_owner_hosts.py), `plan_next_map`). With no other
live host the map does not change, and the slots wait for the host to return.

The new worker rebuilds the slot from the state directory, publishes a last version the relays do not
have yet and then reads the mailbox. Without replicated owner state, `--state-dir` must be storage every
owner host can reach. Sealing `expert_lane_env.MESH_EVL_OWNER_HOST_REPLICA=1` with
`MESH_EVL_OWNER_HOST_REPLICA_CKPT_EVERY=0` (and optional `_ACK_S`, all ALLOWED) streams each slot's journal
to a standby owner host ([expert_owner_host_replica.py](../../mesh/runtime/expert_owner_host_replica.py)) so
takeover does not require shared disk. Evidence that was not folded is still in the relay mailbox. The old
holder is fenced by its stale term. See [experts-and-owner-hosts.md](experts-and-owner-hosts.md).

## See also

- [trunk-fragments-and-homes.md](trunk-fragments-and-homes.md)
- [experts-and-owner-hosts.md](experts-and-owner-hosts.md)
- [admission-and-run-object.md](admission-and-run-object.md)
- [roles-and-trust.md](roles-and-trust.md)
