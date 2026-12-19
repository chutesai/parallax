# Who checks what

One row per artefact: who signs it, who verifies it, and where the verification is in the code. All
signatures are Ed25519.

## Table

| Artefact | Signed by | Verified by | Code path |
|---|---|---|---|
| Genesis (`cluster-genesis.cbor`) | The root key | Every trusted process and the sidecar, against a root public key supplied from outside the work directory | [production_policy.py](../../mesh/control/production_policy.py) `_verify_cluster_genesis_under_root`; [parallax_trust.rs](../../pxp2p/src/parallax_trust.rs) |
| Control-service certificate | The root key | The same processes; its content id must equal `control_service_cert_cid` in the genesis | [production_policy.py](../../mesh/control/production_policy.py) `_control_pubkey_from_root_and_cert` |
| Run object (`run-object.cbor`) | The control-service key | Every trusted process at start, then checked against the policy table | [production_policy.py](../../mesh/control/production_policy.py) `verify_and_enforce_run_object_file` |
| Admission request | The joining learner's node key | Each validator signer and the coordinator | [open_admission.py](../../mesh/control/open_admission.py) `verify_admission_request` |
| Admission record | A quorum of the sealed validators | Relays on every upload; any reader of the admission log | [open_admission.py](../../mesh/control/open_admission.py) `verify_admission_record`; [trunk_auth.py](../../mesh/runtime/backbone/trunk_auth.py) `check_submit_admission` |
| Admission log entry and head | A quorum of the sealed validators; threshold must be a majority | Readers of the log | [open_admission.py](../../mesh/control/open_admission.py) `verify_log_entry`, `verify_log_head`; [validator_admission_service.py](../../mesh/control/validator_admission_service.py) `_require_majority_quorum` |
| Grant | Not signed. A row the data authority writes to the control store in a guarded transaction. The learner's request is a signed RPC. | The trunk home reads the completed-grant record of every grant an offer cites | [grants.py](../../mesh/data/grants.py) `RANGE`, `COMPLETED_GRANT_RECORD`; [intake.py](../../mesh/guards/intake.py) `GrantScopeRegistry` |
| Trunk offer | The learner's node key, over the packet content ids and, when sealed, the scalars and grant ids | The relay before it reads the body and again after; an independent checker on retained offers | [trunk_submit_precheck.py](../../mesh/runtime/backbone/trunk_submit_precheck.py); [trunk_auth.py](../../mesh/runtime/backbone/trunk_auth.py) `verify_submit` |
| Fragment version record | The trunk home's key, listed in `legacy_trunk_home.home_pubkeys` | The relay before it stores the record; the learner before it installs; independent checkers | [trunk_auth.py](../../mesh/runtime/backbone/trunk_auth.py) `verify_and_store_record_proof`, `RecordProofVerifier`; [trunk_independent_oracle.py](../../scripts/trunk_independent_oracle.py) |
| Fragment version blob | Not signed. Named by content id in the signed record. | The learner compares the digest of the installed state with the record's digest | [zblob.py](../../mesh/runtime/trunk_syncer/zblob.py); [wire.py](../../mesh/runtime/trunk_syncer/wire.py) `VersionRecord` |
| Expert evidence | The learner's node key, with a per-identity sequence number | The expert owner host, when `require_signed_expert_evidence` is sealed | [evidence_auth.py](../../mesh/guards/evidence_auth.py) |
| Expert version | The owner host's key (a writer statement naming expert, version and state checksum) | The relay before it keeps the statement; the learner before it installs | [expert_owner_hosts.py](../../mesh/runtime/expert_owner_hosts.py) `sign_version_head`, `verify_version_head` |
| Expert fold | Not signed separately. | A checker recomputes folds from journal rows and compares state checksums | [expert_fold_oracle.py](../../mesh/runtime/expert_fold_oracle.py); [prodshape_ctl.py](../../ops/launch/fine3/prodshape_ctl.py) `check-folds` |
| Owner host map | A quorum of the sealed validators | Relays, owner hosts and learners | [expert_owner_hosts.py](../../mesh/runtime/expert_owner_hosts.py) `verify_map_bytes` |
| Ownership epoch | A quorum of the sealed validators | Relays, the canon server and trunk homes read the verified chain | [ownership_epoch.py](../../mesh/control/ownership_epoch.py) `verify_ownership_epoch`, `read_verified_epoch_chain` |
| Corpus manifest | The control-service key; its digest is sealed in the run object | Canon servers, replicas, the data authority and learners | [canon_trust.py](../../mesh/data/canon_trust.py) `verify_canon_manifest` |
| Corpus block | Not signed. Bound to the manifest by a Merkle proof carried in the block frame. | The learner on every fetch; a replica before it caches | [canon_trust.py](../../mesh/data/canon_trust.py) `verify_block_commitment`; [canon_server.py](../../mesh/data/canon_server.py) `CanonReplicaStore` |
| Corpus read request | The learner's node key, with timestamp and nonce | The canon server | [canon_trust.py](../../mesh/data/canon_trust.py) `verify_block_http_request`; [canon_server.py](../../mesh/data/canon_server.py) `FleetMemberAuthenticator` |
| Sidecar binary capabilities | Not signed. The binary prints the genesis versions it reads. | The launcher, before it starts the sidecar | [production_policy.py](../../mesh/control/production_policy.py) `probe_pxp2p_capabilities`, `refuse_pxp2p_too_old_for_run` |

## Notes on the table

The root key signs two things in normal operation: the genesis and the control-service certificate. The
genesis from version 3 binds the run mode (`production` or `proof`) into `run_genesis_id`, so the holder of
the control-service key cannot replace a production run object with a proof one
(`enforce_genesis_run_mode_binding`).

A validator signer holds one seed. The coordinator holds none; it collects signatures and assembles the
quorum envelope ([validator_admission_service.py](../../mesh/control/validator_admission_service.py)).
A production run needs at least three validators and a threshold of at least two
(`MIN_PRODUCTION_VALIDATORS`, `MIN_PRODUCTION_QUORUM_THRESHOLD`).

Records that use the common envelope are signed over `u16be(len(domain)) || domain || body` with
`domain = parallax/<record>/v1` ([envelope.py](../../mesh/wire/envelope.py) `preimage`). A signature made
for one record name does not verify for another.

The sidecar capability probe is a compatibility check. It protects against starting an old binary on a
new genesis version (`REFUSED_BINARY_TOO_OLD`) and proves nothing about the binary's origin.

## See also

- [Threat model](threat-model.md)
- [Wire formats](../reference/wire-formats.md)
- [Admission and the run object](../concepts/admission-and-run-object.md)
- [Ownership epochs](../design/ownership-epochs.md)
