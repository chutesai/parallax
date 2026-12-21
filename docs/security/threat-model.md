# Threat model

What the run trusts, what it does not, and which check in the code stops a dishonest learner, relay or
trunk home. Every statement names the module that implements it.

## Trusted and untrusted

Trusted, run by the operator: relays, the control store, validators, trunk homes, expert owner hosts, canon
servers and replicas. Each trusted process verifies the run object under a root public key pinned from
outside its work directory before it starts
([production_policy.py](../../mesh/control/production_policy.py), `verify_and_enforce_run_object_file`).

Not trusted: learners, and the network between any two machines.

Trust is not uniform among the trusted roles. A validator holds only its own key and a quorum is needed
for an admission or an ownership epoch. A trunk home's output is signed and can be recomputed by another
party. A relay stores and forwards bytes it cannot sign for.

## A dishonest learner

| Attempt | Check that stops it | Code |
|---|---|---|
| Join without approval, or as many identities | An admission record needs signatures from the sealed validator quorum. Signers and the coordinator enforce per-source rate limits, the sealed `max_nodes` and `class_limits`, and revocation. | [validator_admission_service.py](../../mesh/control/validator_admission_service.py), [open_admission.py](../../mesh/control/open_admission.py) |
| Send an offer under another identity | The offer is signed with the learner's node key. The relay checks that the caller holds the key and that the key is admitted before it reads the body. | [trunk_submit_precheck.py](../../mesh/runtime/backbone/trunk_submit_precheck.py), [trunk_auth.py](../../mesh/runtime/backbone/trunk_auth.py) |
| Claim more tokens or steps than it trained | With `require_grant_ids` the offer cites completed grants inside the signed preimage. The trunk home takes tokens and steps from the data authority's completed-grant records. A grant is used once per fragment. | [grant_citation.py](../../mesh/guards/grant_citation.py), [intake.py](../../mesh/guards/intake.py) `GrantScopeRegistry` |
| Send non-finite, out-of-range or oversized values | Intake checks: finiteness, codec range, element and norm ceilings, sparsity bounds, version lag, per-round and per-hour submission caps. | [intake.py](../../mesh/guards/intake.py) `check_trunk_offer_intake` |
| Send an update with an extreme norm | A running median and MAD per fragment, bounded by a sealed prior. Outliers are refused, large offers are clipped. | [norm_tracker.py](../../mesh/guards/norm_tracker.py) |
| Push against the cohort's direction | Cosine and sign agreement against the coordinate-wise median of the cohort. The default lowers the offer's weight and does not refuse it. | [direction.py](../../mesh/guards/direction.py) |
| Copy another learner's offer, or submit near-copies from several identities | Exact and near-duplicate detection across identities over a window of rounds. | [dedup.py](../../mesh/guards/dedup.py) |
| Dominate a round | A cap on one identity's share of cohort weight; a new identity starts at a sealed fraction of full weight (default 0.10) and ramps over a sealed number of accepted rounds (default 10); all new identities together are capped. | [intake.py](../../mesh/guards/intake.py) `cap_cohort_weight_shares`, `YoungIdentityRamp` |
| Repeat refused offers | Refusals are counted per identity. The trunk home throttles, then quarantines for a sealed time. With `recorded_ledger` the count is a function of the signed records. | [reputation.py](../../mesh/guards/reputation.py), [recorded_ledger.py](../../mesh/guards/recorded_ledger.py) |
| Forge or replay expert evidence | With `require_signed_expert_evidence` the expert owner host checks the sender's signature, its live admitted session and a rising sequence number. A replayed copy is dropped. | [evidence_auth.py](../../mesh/guards/evidence_auth.py) |
| Get a corpus block quarantined by reporting it corrupt | A learner's report moves the block away from the reporter only. A block is quarantined when the trusted side's own digest check fails. False reports are counted and then refused. | [canon_authority_state.py](../../mesh/data/canon_authority_state.py) `record_corrupt_report` |

A production run must seal the reviewed guard profile. Any other value is refused with
`REFUSED_HOLLOW_UPDATE_GUARDS` (`_enforce_update_guards_production`).

## A dishonest relay

A relay carries offers, evidence, records and blobs. It holds no home key, no validator key and no
learner key.

| Attempt | Check that stops it | Code |
|---|---|---|
| Alter an offer in transit | The learner's signature covers the content ids of the packets and, with `require_bound_scalars`, the tokens, steps, norms and grant ids. | [trunk_auth.py](../../mesh/runtime/backbone/trunk_auth.py) `_submit_preimage` |
| Serve a forged fragment version | A learner verifies the home's signature on the record against `legacy_trunk_home.home_pubkeys` in the run object, then compares the digest of the state it installed with the digest in the record. | [trunk_auth.py](../../mesh/runtime/backbone/trunk_auth.py) `RecordProofVerifier`, [zblob.py](../../mesh/runtime/trunk_syncer/zblob.py) |
| Serve a forged expert version | The learner checks the writer's statement against a validator-signed owner host map before it installs. | [expert_owner_hosts.py](../../mesh/runtime/expert_owner_hosts.py) `verify_version_head` |
| Serve altered corpus blocks | Not on the relay path. Blocks come from canon servers and each one is checked against the signed manifest. | [canon_trust.py](../../mesh/data/canon_trust.py) `verify_block_commitment` |

A relay can drop or delay what passes through it. The checks above concern forgery and alteration, not
availability.

## A dishonest trunk home

| Attempt | Check that stops it | Code |
|---|---|---|
| Publish for a fragment it does not hold | With `signed_terms` a relay accepts absolutes and checkpoints only from the holder of the fragment's newest granted term. | [trunk_auth.py](../../mesh/runtime/backbone/trunk_auth.py) `require_fragment_holder` |
| Publish a version that is not the merge of the recorded offers | An independent checker replays the records with code that shares nothing with the home's merge and compares digests. This runs after the fact; it does not block an install. | [trunk_independent_oracle.py](../../scripts/trunk_independent_oracle.py) |
| Use an aggregation that cannot be replayed | `trimmed_mean` and `coord_median` are refused for the trunk on every run (`REFUSED_UNREPLAYABLE_AGGREGATION_MODE`). | [update_guards.py](../../mesh/control/update_guards.py), [production_policy.py](../../mesh/control/production_policy.py) |
| Misstate an identity's standing | With `recorded_ledger` ramp positions and reputation are computed from the record chain by the same function in the home and in the checkers. | [recorded_ledger.py](../../mesh/guards/recorded_ledger.py) `read_ledger` |

## Not covered

- The loss probe (the code calls it layer 3) and the recomputation of duplicated block windows (layer 4)
  need a reference worker. Its `spark` and `mlx` backends are not implemented: `NotImplementedBackend`
  in [reference_worker.py](../../mesh/guards/reference_worker.py) answers `backend_not_implemented` and
  nobody is struck. Poisoning that stays inside the norm, direction and grant bounds is not caught.
- `loss_probe_expected_gain_ppm` defaults to 0, which is calibration mode: the probe records and flags
  nothing ([update_guards.py](../../mesh/control/update_guards.py)).
- The admission signers and the coordinator serve plaintext HTTP
  ([validator_admission_service.py](../../mesh/control/validator_admission_service.py) builds
  `http.server.HTTPServer` with no TLS context;
  [prodshape_ctl.py](../../ops/launch/fine3/prodshape_ctl.py) passes `http://` URLs). Requests and
  signer replies are signed; they are not encrypted.
- Revocation from guard reputation is not wired: `consume_reputation_records` in
  [reputation.py](../../mesh/guards/reputation.py) has no caller in a service.
- `run.learner_tier` is classed REQUIRED, and no production run has been started with it.
- Promotion of learners to expert writers through ownership epochs is not proven; expert writers run on
  trusted owner hosts ([expert_owner_hosts.py](../../mesh/runtime/expert_owner_hosts.py)).
- Re-entry after every relay was down longer than the staleness limit needs a signed record
  ([blackout_resume.py](../../mesh/control/blackout_resume.py)): signed with the root seed in a proof run, or
  authorized with the operator key when `relay_tier_policy.blackout_reentry` is sealed.
- Some switches on trusted hosts are still environment variables, for example
  `MESH_CANON_REPLICA_VERIFY` in [canon_server.py](../../mesh/data/canon_server.py). A production run
  refuses a fixed list of them (`_PRODUCTION_REFUSED_ENV`); that variable is not on the list.
- A dishonest validator quorum, control store or expert owner host is outside this model.

## See also

- [Who checks what](who-checks-what.md)
- [Roles and trust](../concepts/roles-and-trust.md)
- [Update guards and the independent checker](../concepts/update-guards-and-checker.md)
- [Sealed run and policy](../design/sealed-run-and-policy.md)
