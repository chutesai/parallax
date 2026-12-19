# Push-only learners

A learner opens outbound connections to operator-run nodes and accepts none. This note lists the places
in the code that enforce the rule and what a learner reads through a relay.

## The rule

A learner never listens on a network address and never connects to another learner. Everything it sends
or receives travels over a connection it opened to a relay, the admission coordinator or a canon server.
A learner behind NAT or a firewall that allows outbound traffic needs no port forwarding.

```mermaid
flowchart LR
  L[Learner] -->|public parameters| P[Relay parameter server]
  L -->|admission request| A[Admission coordinator]
  L -->|offers and evidence| R[Relay]
  L -->|version and record reads| R
  L -->|corpus blocks| C[Canon server or replica]
  R --> H[Trunk home]
  R --> O[Expert owner host]
```

No arrow points at the learner.

## The sidecar's participant role

The sidecar ([pxp2p/src](../../pxp2p/src/parallax_node.rs)) has two roles, `relay` and `participant`,
selected with `--parallax-role`. A learner runs it as `participant`. In that role:

- `--listen` is refused at argument parsing with `ROLE_DENIED` and the message
  `participant listen forbidden`.
- The swarm never calls `listen_on`; only the relay role reaches that call.
- `DialGuard`, the first behaviour of the swarm, denies every pending and every established inbound
  connection with `ROLE_DENIED` when the process is not a relay.
- `DialGuard` authorises every outbound dial. The peer must be the bootstrap peer given at start, a
  relay pinned for re-contact, or a member of the control-signed relay set whose peer record validates;
  the address must be one that record lists. Any other peer is refused with `NOT_IN_RELAY_SET` or
  `CERT_INVALID`.
- Only relay-set members are added as explicit gossip peers.
- The local API socket must bind a loopback address (`api bind must be loopback`).
- `--rendezvous` is refused.

The entry point without a role ([main.rs](../../pxp2p/src/main.rs), `trainer_should_listen`) listens only
when the node role is `syncer` or `MESH_PX_LISTEN` is set to a value other than `0`.

## Tests

[m6_participant_no_listen_and_inbound_guard.rs](../../pxp2p/tests/m6_participant_no_listen_and_inbound_guard.rs)
starts real sidecar processes and inspects their listening sockets with `lsof`:

- `legacy_entry_point_without_role_holds_no_p2p_listening_socket` asserts that the only listening
  socket is the loopback control port.
- `parallax_participant_holds_no_p2p_listening_socket` asserts that a participant started with
  `--listen` exits with an error and that one started without it holds only the loopback API socket.

A unit test in `parallax_node.rs`, `m6_participant_dial_guard_denies_inbound_connections`, checks that
a participant swarm has zero listeners and that its guard denies inbound connections while a relay's
guard allows them.

## What the run object may not seal

The production policy refuses any sealed setting that would open a path between learners
([production_policy.py](../../mesh/control/production_policy.py)):

| Setting | Class | Refusal |
|---|---|---|
| `legacy_trunk_home.trunk_swarm` | PROOF-ONLY | `REFUSED_EXPERIMENTAL_TRUNK_SWARM` |
| Any template key or value starting `MESH_EVL_SWARM` or `MESH_EVL_AGG_` | PROOF-ONLY | `REFUSED_LEARNER_PEER_PATH` |
| `run.rendezvous_enabled` | FORBIDDEN | `REFUSED_FORBIDDEN_KEY` |

The peer-to-peer code these keys select exists in the tree
([swarm.py](../../mesh/runtime/trunk_syncer/swarm.py)) and runs only in proof runs.

## Relay reads

A learner reads published state by asking a relay. The calls are defined in
[backbone.proto](../../mesh/runtime/backbone/backbone.proto):

- `TrunkHead` and `TrunkBatchHead` return the newest version of one or many fragments.
- `TrunkFetchVersion` returns the records after a version, with their blobs.
- `TrunkFetchAbsolute` returns a full fragment state.
- `SyncExperts` and `FetchBlob` return expert versions.

A learner may dial any relay. A relay that is not the home of a fragment forwards offers to the home and
serves records it pulled from the home. The relay does not decode packets or blobs; it stores bytes under
their content id. What a learner installs is checked against signatures and digests, described in
[Who checks what](../security/who-checks-what.md).

## See also

- [Threat model](../security/threat-model.md)
- [Roles and trust](../concepts/roles-and-trust.md)
- [Joining as a volunteer](../run/volunteer/join.md)
- [Design notes](index.md)
