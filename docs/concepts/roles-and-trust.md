# Roles and trust

This page lists every role of a run, the keys each role holds, who opens connections to whom, and where the
trust boundary lies.

## The boundary

Learners are untrusted. Every other role is run by the operator and is trusted for a stated, narrow purpose.
A learner opens outbound connections only. The join tool starts the learner's sidecar with `MESH_PX_LISTEN=0`
([learner_join.py](../../ops/launch/fine3/learner_join.py)), and the sidecar then opens no listening port
([main.rs](../../pxp2p/src/main.rs), `trainer_should_listen`). Sealed keys that would let learners serve or
dial each other (`legacy_trunk_home.trunk_swarm`, `legacy_trunk_home.dist_mirrors`) are classed PROOF-ONLY in
[production_policy.py](../../mesh/control/production_policy.py) and are refused in a production run.

```mermaid
flowchart LR
  subgraph untrusted [Untrusted]
    L[Learner and sidecar]
  end
  subgraph operator [Operator run]
    PP[Public parameters server]
    AC[Admission coordinator]
    VS[Validators]
    R[Relays]
    CS[Control store]
    TH[Trunk homes]
    OH[Expert owner hosts]
    CN[Canon server and replica]
    RW[Reference worker]
  end
  L --> PP
  L --> AC
  L --> R
  L --> CN
  AC --> VS
  AC --> CS
  R --> CS
  VS --> CS
  TH --> R
  TH --> CS
  OH --> R
  OH --> CS
  CN --> CS
  TH --- RW
```

An arrow points from the side that opens the connection. The trunk homes and the reference worker share a
spool directory and open no connection to each other.

## Roles

| Role | What it does | Keys it holds |
|---|---|---|
| Learner | Trains on granted corpus blocks, sends offers and evidence, installs published versions. | Its own Ed25519 node key. No key of the run. |
| Sidecar | The `pxp2p` process beside a learner or a relay that carries its network traffic. | None of its own. |
| Relay | Terminates learner connections, stores offers and published versions, serves the grant authority, publishes the signed control head. | A TLS certificate from the run's certificate authority and its relay identity. |
| Control store | The etcd voters that hold the run's committed records. | Mutual TLS certificates from the run's certificate authority. |
| Validator | Signs admissions, ownership epochs and the owner host map as one member of a sealed quorum. | One Ed25519 seed per validator. |
| Admission signer | A validator's signing process for admission records. | That validator's seed only. |
| Admission coordinator | Collects signatures from the signers and publishes the admission record. | Its own coordinator key. No validator seed. |
| Trunk home | Merges offers for its trunk fragments and publishes signed fragment versions. | One home key. Its public key is sealed in `legacy_trunk_home.home_pubkeys`. |
| Expert owner host | Runs one worker per owner slot assigned to it and folds evidence into expert versions. | One host key. The key is on the validators' allow list and is not sealed. |
| Owner host assigner | One per validator. Proposes and signs the owner host map. | That validator's seed. |
| Canon server | Serves corpus blocks with Merkle inclusion proofs. | A TLS certificate. No signing key. |
| Canon replica | Caches blocks from the canon server and serves them. | A replica key that authenticates its reads from the canon server. The canon server is started with the matching public key on its allow list. |
| Distribution mirror | Serves content-addressed blobs of the model export over HTTP. | None. |
| Public-parameters server | Serves the run object, the root public key, the certificate authority and the public cluster file. | A TLS certificate. |
| Reference worker | Answers recompute and loss probe requests from the trunk homes. | None. |

The roles are implemented in these modules: relays in
[dyn_relay](../../mesh/runtime/backbone/dyn_relay/runtime.py), admission in
[validator_admission_service.py](../../mesh/control/validator_admission_service.py), trunk homes in
[run_syncer_home.py](../../ops/a1/run_syncer_home.py), owner hosts in
[expert_owner_host.py](../../mesh/runtime/expert_owner_host.py) and
[expert_owner_hosts.py](../../mesh/runtime/expert_owner_hosts.py), corpus servers in
[canon_server.py](../../mesh/data/canon_server.py), mirrors in
[blob_mirror.py](../../mesh/participant/blob_mirror.py), public parameters in
[public_params.py](../../ops/launch/fine3/public_params.py), the reference worker in
[reference_worker.py](../../mesh/guards/reference_worker.py).

## What each trusted role is trusted for

- A relay is trusted to be available and to enforce intake caps. A learner does not take a relay's word for
  a trunk version: it verifies the home's signature on the record against the sealed home keys
  ([trunk_auth.py](../../mesh/runtime/backbone/trunk_auth.py)).
- A validator alone can admit nobody. The signer and the coordinator refuse to run unless the sealed
  threshold is a majority of the sealed validators (`_require_majority_quorum`).
- The coordinator holds no validator seed. A signer accepts a coordinator call only when it is signed by a
  key sealed in `open_admission.coordinator_pubkeys` ([open_admission.py](../../mesh/control/open_admission.py)).
- A canon server and a mirror are trusted for nothing about content. The learner checks each corpus block
  against the Merkle root sealed in the run object ([canon_trust.py](../../mesh/data/canon_trust.py)) and
  each blob against its content id.
- A trusted role that reads the run object verifies it under a root public key that is pinned from outside
  the work tree. See [admission-and-run-object.md](admission-and-run-object.md).

## What a learner is given

The join tool takes the address of a public-parameters server, the SHA-256 of the root public key, optionally
the SHA-256 of the run's certificate authority, and an admission address. It is given no control store
endpoint and no key of the run. It generates the learner's node key, fetches and verifies the public
parameters under the two pins, and asks the coordinator for an admission record signed by the validator
quorum.

## Limits

- The reference worker's `spark` and `mlx` backends answer `backend_not_implemented`. See
  [update-guards-and-checker.md](update-guards-and-checker.md).
- The sealed key `run.learner_tier`, which keeps learner sessions out of the control store, is REQUIRED in a production run.

## See also

- [training-round.md](training-round.md)
- [admission-and-run-object.md](admission-and-run-object.md)
- [trunk-fragments-and-homes.md](trunk-fragments-and-homes.md)
- [experts-and-owner-hosts.md](experts-and-owner-hosts.md)
