# Experts and owner hosts

This page covers who writes expert state, what evidence is, how a fold produces a new expert version, and how
owner slots are assigned to expert owner hosts.

## Experts and ownership

The model's routed layers hold experts. Each expert is two ternary code matrices with their scales and is
named on the wire as `moe<layer>.expert<e>`. Learners do not write expert state. A learner trains an adapter
on top of the experts it routes to and sends the result as evidence. One writer per expert folds the evidence
of many learners into the next version of that expert.

In a production run the writers are expert owner hosts, which the operator runs. The policy requires the
sealed expert profile to say so ([production_policy.py](../../mesh/control/production_policy.py),
`_enforce_expert_lane_required_production`):

| Key in `legacy_trunk_home.expert_lane_config.env` | Required value |
|---|---|
| `MESH_EVL_OWNER_HOSTING` | `trusted_hosts` |
| `MESH_EVL_OWNER_HOST_SLOTS` | an integer of at least 1 |
| `MESH_EVL_OWNER_HOST_GENESIS` | the SHA-256 of the genesis bank manifest |
| `MESH_EVL_POLL_AUTH` | `1` |

## Owner slots

An owner slot is a stable name for a block of experts. Expert `e` of every layer belongs to slot
`e mod slots` (`slot_of` in [expert_owner_hosts.py](../../mesh/runtime/expert_owner_hosts.py)). The slot
number is also the slot's composer id, which is its mailbox on the relays. Composer ids below the number of
slots are reserved for the slots (`reserved_owner_slot_end`).

No host key and no learner identity is sealed for a slot. Which host holds a slot is written in the owner
host map, a record in the control store signed by the sealed validator quorum.

```mermaid
flowchart LR
  H[Owner host] -->|leased liveness record| CS[Control store]
  A[Assigner of each validator] -->|proposal and signature| CS
  CS -->|signed map| R[Relays]
  CS -->|signed map| H
  H -->|one worker per slot| R
```

## Assignment

Records, all under the run's `ownership` partition of the control store:

- `owner-hosts/live/<host key>`: a liveness record signed by the host key and attached to a control store
  lease. It disappears when the host stops renewing it.
- `owner-hosts/map`: the current map. Each slot has a holder key and a term.
- `owner-hosts/proposal/<seq>` and `owner-hosts/sig/<seq>/<validator id>`: a proposed next map and the
  validators' signatures on it.

One assigner runs per validator with that validator's one key and its own allow list of host keys
(`python -m mesh.runtime.expert_owner_hosts assign`). `plan_next_map` moves a slot only when it has no holder
or its holder has no live record, and only to a live host. Among live hosts it picks the one that holds the
fewest slots. A validator signs a proposal only when `proposal_is_justified` passes from its own reading of
the liveness records: the new holder is allowed and live, the current holder is not live, and the slot's term
rises by exactly one. Anyone can assemble the map once the sealed threshold of signatures exists.

Relays enforce the map. Registration, mailbox polling and publication for a slot are accepted only from the
key the map names, and publication only at the slot's current term. A host that lost a slot is fenced by its
stale term.

## Evidence

A learner signs each evidence delivery and sends it through a relay to the slot of the expert. With
`update_guards.require_signed_expert_evidence` sealed, the owner checks for every delivery
([evidence_auth.py](../../mesh/guards/evidence_auth.py)):

1. The delivery is signed by the learner it names, and that learner holds a live admitted session. The key
   comes from the validator-signed admission record inside the learner's session proof.
2. The signed body carries a sequence number above every number already accepted from that identity. A copy
   of an earlier delivery is dropped without a strike against its author.
3. The evidence does not name a learner other than its signer.

## The fold

The host process runs one worker per slot that the map gives to its key
([expert_owner_host.py](../../mesh/runtime/expert_owner_host.py)). A worker holds no model and needs no
accelerator. It loads the first version of its experts from the genesis bank and refuses a bank whose manifest
digest differs from the sealed one
([expert_owner_host_genesis.py](../../mesh/runtime/expert_owner_host_genesis.py)).

Verified evidence rows wait in a per-expert queue, one newest row per sender, and are released together when
the expert's window closes ([expert_owner_host_queue.py](../../mesh/runtime/expert_owner_host_queue.py)). A
fold then:

1. selects contributors and weights them, with a decay for evidence built on an older version and a clip on
   outlier norms;
2. merges the weighted contributions into the expert's full-precision master;
3. requantizes the master to ternary codes and scales;
4. computes the SHA-256 checksum of the new state.

Before the result is published the worker appends the rows it folded, in order, and the resulting version and
checksum to a journal in `--state-dir` and syncs it. Evidence is acknowledged to the relay only after the fold
that consumed it is journalled and published.

## Takeover

A worker that starts on a slot, after a restart or after the map moved the slot to another host, rebuilds the
slot from the newest slot checkpoint and the journal entries after it, checks every replayed version against the recorded checksum, publishes a last version
the relays do not have yet, and only then reads the mailbox. Rows that were not folded are still in the relay
mailbox and are delivered to the new holder. Without replicated owner state, `--state-dir` must be storage
every owner host can reach; sealing `expert_lane_env.MESH_EVL_OWNER_HOST_REPLICA=1` with
`MESH_EVL_OWNER_HOST_REPLICA_CKPT_EVERY=0` (ALLOWED) keeps each slot's journal on a standby owner host so
takeover works without shared disk
([expert_owner_host_replica.py](../../mesh/runtime/expert_owner_host_replica.py)).

With `--journal-history drop`, the default, a checkpoint drops the journal entries it covers. The independent
fold check needs the whole journal, so a host that is to be checked runs with `--journal-history keep`.

## Ownership epochs

[ownership_epoch.py](../../mesh/control/ownership_epoch.py),
[ownership_planner.py](../../mesh/control/ownership_planner.py) and
[ownership_validator.py](../../mesh/control/ownership_validator.py) implement validator-signed ownership
epochs: a chain of records that names one writer per expert block among admitted learners, with planned
handoff and failover. Each validator runs its own process with its own key and never signs two bodies for one
epoch number. `run.ownership_epochs` is REQUIRED and enabled in a production run. With trusted owner hosts
sealed, the writers of expert versions are the owner slots described above. A validator that finds no
eligible learner to adopt a block logs `OWNERSHIP_BLOCKS_FROZEN_ALARM`.

[ownership_recompute_verifier.py](../../mesh/control/ownership_recompute_verifier.py) recomputes a fold from
signed evidence for that lane. The check of owner host folds is described in
[update-guards-and-checker.md](update-guards-and-checker.md).

## See also

- [training-round.md](training-round.md)
- [roles-and-trust.md](roles-and-trust.md)
- [update-guards-and-checker.md](update-guards-and-checker.md)
- [outages-and-takeover.md](outages-and-takeover.md)
