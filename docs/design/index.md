# Design notes

Each note explains one design decision and points at the code that implements it. The notes describe the
code as it is. Where something is not built the note says so.

## Notes

| Note | What it covers |
|---|---|
| [Push-only learners](push-only-learners.md) | A learner dials out to operator-run nodes and never listens or connects to another learner. What the sidecar refuses in the participant role. |
| [Sealed run and policy](sealed-run-and-policy.md) | One signed run object, a run mode fixed by the root-signed genesis, and a table that classes every sealed key REQUIRED, ALLOWED, PROOF-ONLY or FORBIDDEN. |
| [Deterministic merge](deterministic-merge.md) | Fixed-order arithmetic in the trunk merge, outer step and publication, so that a second machine rebuilds a published version bit for bit. What is not covered. |
| [Ownership epochs](ownership-epochs.md) | Validator-signed records that name one writer per block of experts. The planner, the validator, the recompute verifier and the owner host map. |
| [Corpus blocks and grants](corpus-blocks-and-grants.md) | The block format, the Merkle chain from the run object to a block, canon servers and replicas, the schedule, grants and quarantine. |

## Where the code is

| Note | Main modules |
|---|---|
| Push-only learners | [parallax_node.rs](../../pxp2p/src/parallax_node.rs), [m6_participant_no_listen_and_inbound_guard.rs](../../pxp2p/tests/m6_participant_no_listen_and_inbound_guard.rs) |
| Sealed run and policy | [production_policy.py](../../mesh/control/production_policy.py), [schema.py](../../mesh/control/schema.py) |
| Deterministic merge | [merge.py](../../mesh/runtime/trunk_syncer/merge.py), [trunk_independent_oracle.py](../../scripts/trunk_independent_oracle.py) |
| Ownership epochs | [ownership_epoch.py](../../mesh/control/ownership_epoch.py), [ownership_validator.py](../../mesh/control/ownership_validator.py) |
| Corpus blocks and grants | [blockfmt.py](../../ops/data/corpus10t/canon/blockfmt.py), [canon_server.py](../../mesh/data/canon_server.py), [grants.py](../../mesh/data/grants.py) |

## See also

- [Documentation index](../index.md)
- [Threat model](../security/threat-model.md)
- [Who checks what](../security/who-checks-what.md)
- [Wire formats](../reference/wire-formats.md)
