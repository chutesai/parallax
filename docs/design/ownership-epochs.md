# Ownership epochs

An ownership epoch is a validator-signed record that names one writer for every block of experts. This
note covers the record, the planner that proposes it, the validator that signs it, and the verifier that
recomputes a fold.

## Where it applies

Experts are grouped into `B` blocks by the sealed `geometry`. Each block has one writer: the process
allowed to publish new versions of the block's experts. The sealed key `ownership_epochs` with
`enabled: true` turns the mechanism on. A production run must seal it
([production_policy.py](../../mesh/control/production_policy.py), `_enforce_ownership_epochs_production`).
Whether it is active is read from the run object and from nothing else
([ownership_epoch.py](../../mesh/control/ownership_epoch.py), `dynamic_ownership_epochs_enabled`).

In the production shape the expert writers are owner slots on trusted hosts, assigned by a second
validator-signed record, the owner host map
([expert_owner_hosts.py](../../mesh/runtime/expert_owner_hosts.py)). That module's docstring states
that promotion of learners to writers through the epoch mechanism is not proven. The owner host map is
described at the end of this page.

## The epoch record

Defined in [ownership_epoch.py](../../mesh/control/ownership_epoch.py). The body is a canonical CBOR map
with exactly these keys:

| Key | Content |
|---|---|
| `v` | 1 |
| `run_genesis_id`, `run_id`, `lineage_id` | Must equal the run object's |
| `epoch` | Number of this epoch, from 0 |
| `prev_epoch_digest` | SHA-256 of the previous epoch's body; 32 zero bytes at epoch 0 |
| `effective_head_seq` | Control head sequence from which the epoch applies |
| `created_unix_ms` | Creation time |
| `blocks` | One entry per block, `0..B-1` in order |
| `composer_map` | Identities that hold a writer or standby role, sorted, with their composer ids |

A block entry holds `block`, `writer_pid`, `writer_inc`, `writer_composer_id`, `term`, `state`
(`ACTIVE` or `FROZEN`), `standbys` (at most four), `handoff_mode` (`genesis`, `retain`, `planned` or
`failover`) and `handoff_state_digest`.

The signed container is `{v, body, signatures}`. Each signature entry names a validator id and key id.
The signed bytes are the envelope preimage for the record name `ownership-epoch`. The container may not
exceed 128 KiB.

## Verification

`verify_ownership_epoch` checks, and refuses on the first failure:

1. the body against the schema above and against the run object's ids and geometry;
2. every signature: known validator, no validator twice, key id matches, signature valid;
3. the count of valid signatures against the sealed threshold;
4. against the previous epoch: the number rises by one, `prev_epoch_digest` matches, and
   `effective_head_seq` does not fall;
5. per block: a changed writer needs `term + 1` and a `planned` or `failover` handoff; an unchanged
   writer keeps its term and has `retain`;
6. a `planned` or `failover` handoff to an active writer carries a non-zero state digest.

`read_verified_epoch_chain` reads every epoch at one control-store revision and verifies the whole chain.
Relays, the canon server and the trunk syncer's roster call it.

```mermaid
sequenceDiagram
  participant P as Proposer
  participant S as Control store
  participant V as Validators
  participant R as Relays
  P->>S: unsigned proposal
  V->>S: read proposal and liveness
  V->>S: one vote each
  V->>S: assembled epoch once the threshold is met
  R->>S: read and verify the chain
```

## Planner

[ownership_planner.py](../../mesh/control/ownership_planner.py), `plan_ownership_epoch`, computes the
next body from the previous epoch and a list of candidates. It is deterministic: the same inputs give
the same body.

- One writer per active block and up to `standby_count` standbys (default 2).
- A block whose writer is still eligible keeps that writer and its term.
- Eligibility and capacity come from relay observations (`PromotionPolicy`: session age, completed
  grants, measured transfer rate, flap count). A self-declared capacity class is not used.
- A block with no eligible writer is `FROZEN`.
- Only `rank_count == 1` is supported; any other value is refused.

## Validator

[ownership_validator.py](../../mesh/control/ownership_validator.py), `OwnershipValidatorNode`, runs once
per validator with that validator's seed only. Before it signs a proposal, `verify_proposal` checks:

- chain continuity from the latest verified epoch;
- that it has not signed a different body for the same epoch number (kept in a state file);
- that every active writer has a live session and a valid admission;
- for a planned handoff, that the state digest equals the `handoff-ready` record;
- for a failover, that the old writer's liveness has failed, the state digest is non-zero, and a
  quorum-signed fence of the old writer was published first.

With `auto_adopt` a validator proposes a failover itself when a writer's lease expires. When no eligible
adopter has capacity it logs `OWNERSHIP_BLOCKS_FROZEN_ALARM`. The entry point is
[run_ownership_validator.py](../../ops/launch/fine3/run_ownership_validator.py).

## Recompute verifier

[ownership_recompute_verifier.py](../../mesh/control/ownership_recompute_verifier.py) is a separate
implementation of one expert fold. It imports no code from the fold controller.

- `verify_signed_learner_evidence` checks each learner's signature over its evidence bytes.
- `independent_recompute_expert_fold` rebuilds the fold from the state before it and the verified
  evidence.
- `verify_folded_state_against_recomputation` requires equal ternary codes, scales within 1e-6 and an
  equal state digest.
- `audit_sqlite_evl_two_writer_history` reads the relays' expert log databases and the verified epoch
  chain and checks that no block and term had two writers.

No service in this tree calls the recompute verifier; it is a library.

## Owner host map

With `MESH_EVL_OWNER_HOSTING = trusted_hosts` sealed, expert `e` belongs to slot `e % slots`. The owner
host map names the host key that holds each slot and a term per slot. Each validator runs an assigner
with its own key and its own list of allowed host keys; a slot moves only when its holder has no live
record. Relays accept registration, mailbox polling and state publication for a slot only from the key
the map names, at the slot's current term.

## See also

- [Experts and owner hosts](../concepts/experts-and-owner-hosts.md)
- [Outages and takeover](../concepts/outages-and-takeover.md)
- [Who checks what](../security/who-checks-what.md)
- [Wire formats](../reference/wire-formats.md)
