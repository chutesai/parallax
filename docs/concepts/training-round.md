# A training round

This page follows one learner step to a published version: the grant of corpus blocks, the local steps, the
offer for each trunk fragment, the home's merge, the signed record, and the install. The expert lane runs in
parallel and is described at the end.

```mermaid
sequenceDiagram
  participant L as Learner
  participant C as Canon server
  participant R as Relay
  participant H as Trunk home
  participant O as Owner host slot
  L->>R: ask for a grant
  R-->>L: grant of block ranges
  L->>C: fetch blocks
  C-->>L: blocks with Merkle proofs
  L->>R: complete the grant
  Note over L: local training steps
  L->>R: signed offer for one fragment
  H->>R: pull offers of its fragments
  Note over H: guards, merge, outer step
  H->>R: publish signed record and blob
  L->>R: poll records
  R-->>L: record and blob
  Note over L: verify, install, compare digest
  L->>R: signed evidence for an expert
  O->>R: poll the slot mailbox
  Note over O: fold, journal
  O->>R: publish expert version
  L->>R: pull expert version
```

## 1. Grant

The grant authority is a service inside the relays that keeps all its state in the control store
([grants.py](../../mesh/data/grants.py), [canon_authority_state.py](../../mesh/data/canon_authority_state.py)).
A learner asks it for a grant and receives ranges of corpus blocks. The canon servers never serve grants
([canon_server.py](../../mesh/data/canon_server.py)).

The learner fetches the granted blocks from the URLs sealed in `canon_corpus.block_server_urls` and fails over
between them. For every block it verifies the SHA-256 of the decompressed bytes and a Merkle inclusion proof
against the root sealed in the run object ([canon_stream.py](../../mesh/data/canon_stream.py),
[canon_trust.py](../../mesh/data/canon_trust.py)). A block that fails is reported to the grant authority.
When the blocks are consumed the learner completes the grant.

## 2. Local steps and the offer

The learner keeps, per trunk fragment, a copy of the published state with its version and digest. At the
fragment's scheduled step it encodes the difference between its trained parameters and the published state
and sends one envelope for that fragment and version ([learner.py](../../mesh/runtime/trunk_syncer/learner.py)).
An envelope carries two merge classes, `rda` and `avg`, each as sparse frames named by content id
([wire.py](../../mesh/runtime/trunk_syncer/wire.py)).

The learner signs the offer with its node key. Under the production update guards profile the signed part
covers the token and step counts, the norms and the ids of the completed grants the offer was trained on
([grant_citation.py](../../mesh/guards/grant_citation.py)). With `legacy_trunk_home.offer_coding` sealed as
`compact1` the frames are uploaded in a compact coding that the relay expands and checks against the signed
content id before it stores them ([csrc_compact.py](../../mesh/runtime/backbone/csrc_compact.py)).

## 3. Relay

The relay verifies the learner's signature and admission ([trunk_auth.py](../../mesh/runtime/backbone/trunk_auth.py)),
applies the sealed intake caps and holds the envelope for the fragment's home
([trunk_home.py](../../mesh/runtime/backbone/trunk_home.py)). The caps are described in
[publication-and-bandwidth.md](publication-and-bandwidth.md).

## 4. Home: guards and merge

The home of the fragment pulls the envelopes from its relay. For each offer the update guards check the
values, the sparsity, the cited grants, the norm, the direction against the cohort and duplicates, and set a
weight ([engine.py](../../mesh/guards/engine.py)). The home takes tokens and steps from the grant
authority's completed-grant record and ignores the counts the offer states. The layers are listed in
[update-guards-and-checker.md](update-guards-and-checker.md).

The home merges the admitted cohort per class ([merge.py](../../mesh/runtime/trunk_syncer/merge.py)), applies
the outer step ([outer.py](../../mesh/runtime/trunk_syncer/outer.py)) and encodes the whole update of the
fragment as one blob ([publish.py](../../mesh/runtime/trunk_syncer/publish.py)).

## 5. Record and publication

The home writes one version record for the transition from version `v` to `v+1`. A record is `UPDATE` with
the content id of the blob, or `NOOP` with a reason. A `NOOP` still consumes the version. Each contributor
row carries a disposition: `accepted` or `rejected:<reason>`. An offer that arrived late has no row.

The home signs the record with its home key. The relay commits the record as a compare-and-swap on the
fragment, the previous version, the previous digest and the term, under the home's unexpired lease, and
copies committed records to its peer relays.

## 6. Install

The learner polls records for its fragments. It installs a record only when the home's signature verifies
against `legacy_trunk_home.home_pubkeys` in the run object. It applies the blob to its copy of the published
state, recomputes the digest and compares it with the digest in the signed record
([install.py](../../mesh/runtime/trunk_syncer/install.py)). Wrong bytes are not installed. The record's
disposition resolves the learner's pending offer. What a rejected or absent offer carried is credited back in
full to the learner's residual.

## The expert lane

Experts are not merged by trunk homes. A learner sends signed evidence for an expert to a relay, addressed to
the owner slot of that expert. The slot's worker on an expert owner host polls the slot's mailbox, checks the
sender's signature, admitted session and sequence number ([evidence_auth.py](../../mesh/guards/evidence_auth.py)),
folds the evidence into the expert's state, appends the fold's inputs and the resulting checksum to its
journal, and publishes the new expert version to the relays. Evidence is acknowledged to the relay only after
the fold that consumed it is journalled and published. Learners pull the new version. See
[experts-and-owner-hosts.md](experts-and-owner-hosts.md).

## See also

- [roles-and-trust.md](roles-and-trust.md)
- [trunk-fragments-and-homes.md](trunk-fragments-and-homes.md)
- [update-guards-and-checker.md](update-guards-and-checker.md)
- [publication-and-bandwidth.md](publication-and-bandwidth.md)
- [outages-and-takeover.md](outages-and-takeover.md)
