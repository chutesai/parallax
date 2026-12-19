# Trunk fragments and homes

This page covers what a trunk fragment is, how fragments are assigned to trunk homes, what a term is, and what
a home persists and publishes.

## Fragments

The trunk is the part of the model that every learner trains and every learner installs. It is split into
`legacy_trunk_home.n_fragments` fragments (1 to 256; the launch template seals 24). A fragment is a fixed set
of tensors or tensor slices. Its state is those slices in canonical key order, each flattened and
concatenated into one vector ([learner.py](../../mesh/runtime/trunk_syncer/learner.py), `FragmentLayout`).

Each fragment has its own chain of versions. Version `v+1` is produced from version `v` by exactly one
version record, so fragments advance independently of each other. A learner holds one copy of the published
state, one version number and one digest per fragment.

The sealed block that configures the lane is `legacy_trunk_home`, selected by `trunk_authority` set to
`legacy_home`. Its allowed keys and their checks are in
[trunk_authority.py](../../mesh/control/trunk_authority.py).

## The home map

A home is one process that merges offers for a subset of the fragments
([run_syncer_home.py](../../ops/a1/run_syncer_home.py)). The launch tool decides the mapping at `finalize`
([launch_common.py](../../ops/launch/fine3/launch_common.py)) with `compute_home_map` from
[trunk_home_map.py](../../mesh/runtime/trunk_home_map.py):

- Fragment `p` belongs to home `p mod n_homes`.
- Home `i` is attached to relay `i mod` the number of relays and has holder id `100 + i`.
- The map is sealed as `legacy_trunk_home.home_map`, a list of `fragment=relay` entries.
- Each home gets its own Ed25519 key. The public keys are sealed as `legacy_trunk_home.home_pubkeys`, keyed by
  holder id.

```mermaid
flowchart LR
  F0[Fragments 0 3 6 ...] --> H0[Home 0] --> R0[Relay 0]
  F1[Fragments 1 4 7 ...] --> H1[Home 1] --> R1[Relay 1]
  F2[Fragments 2 5 8 ...] --> H2[Home 2] --> R2[Relay 2]
```

The diagram shows three homes on three relays. A home dials its relay. Learners never dial a home: they send
offers to a relay and read records from a relay.

Envelopes and records carry a digest of the home map and the run epoch (`home_map_binding`), so an offer built
under one map is not accepted under another.

Three sealed keys change how the map can move during a run. The policy table in
[production_policy.py](../../mesh/control/production_policy.py) keeps the first two out of a production run and
permits the third, so a production run has the static map above.

| Key | What it selects | Module |
|---|---|---|
| `dynamic_homes` | Failover and rebalance of fragments between homes | [trunk_home_map.py](../../mesh/runtime/trunk_home_map.py) |
| `relay_ids` | Relays named by key instead of address; the holder of a seat comes from a validator-signed home map record | [trunk_seats.py](../../mesh/runtime/trunk_seats.py) |
| `signed_terms` | Terms granted by the validator quorum instead of by a relay | [trunk_term_grant.py](../../mesh/runtime/trunk_term_grant.py) |

## Terms

A home holds a lease on its fragments at its relay. The lease has a term, an integer that only rises
([trunk_home.py](../../mesh/runtime/backbone/trunk_home.py), the `lease` method):

- A vacant or expired lease goes to the claimant at the previous term plus one.
- The holder renews by presenting its token. The term stays the same.
- A claim from the same holder id without a valid token is a re-claim at the same term with a new token, so
  a restarted home resumes at once.
- A different holder on a live lease is refused.

A record commits only under the exact unexpired lease, and the commit compares the term. Every record names
the term it was signed at.

### Term grants

With `signed_terms` sealed, a term is a grant: the statement of run, fragment, term, holder id and home key,
signed by a quorum of the sealed validators. Each validator signs a claim only when it is signed by the home
key sealed for that holder, only for a term above every term it has signed for the fragment, and for one home
per fragment and term. `verify_grant` refuses a run whose threshold is not a majority of the validators. Each
grant names the grant it follows. Two verified grants of one fragment and term to different homes raise the
alarm `TRUNK_TERM_SPLIT`, and the fragment is not served from that term on. A relay and a learner check
`GrantBook.allows` before they believe a record signed at a term.

A production run may seal `signed_terms`, which is ALLOWED. Without it the relay that holds the lease mints the term.

## What a home persists

- In its state directory: the lease, a pointer to its newest checkpoint and its configuration
  (`LEASE_FILE`, `POINTER_FILE`, `CONFIG_FILE` in [syncer.py](../../mesh/runtime/trunk_syncer/syncer.py)).
- At the relays: checkpoints. A checkpoint of a fragment names by content id the published state, the outer
  step's momentum and the controller state, with the run epoch and the cursor into the relay's envelopes
  ([wire.py](../../mesh/runtime/trunk_syncer/wire.py), `Checkpoint`). The relay replicates a checkpoint to
  its peer relays.

On start with `--resume auto` a home resumes from its newest checkpoint and replays the records and retained
offers after it.

## What a home publishes

- One version record per fragment version, signed with the home key.
- For an `UPDATE` record, the blob named by the record's content id.
- The absolute published state of a fragment at each checkpoint, so a learner that is far behind can fetch a
  whole fragment instead of a chain of blobs.

Each home serves a status endpoint: `GET /status` returns per fragment the version, digest and round
statistics, and `GET /healthz` returns 200 while the loop runs and the lease is held.

## See also

- [training-round.md](training-round.md)
- [publication-and-bandwidth.md](publication-and-bandwidth.md)
- [outages-and-takeover.md](outages-and-takeover.md)
- [update-guards-and-checker.md](update-guards-and-checker.md)
