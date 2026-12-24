# Host layout

Which trusted role runs on which host in the reference layout, the ports each uses, what learners must be able to reach, and where each key lives. It also states which multi-host layouts the tooling supports.

## Reference layout: two hosts

The start procedure in [start-ceremony.md](start-ceremony.md) uses two trusted hosts. The examples call them `HOST_A=192.0.2.10` and `HOST_B=192.0.2.20`.

| Host | Roles |
|---|---|
| A | control store (three voters), corpus origin, three relays, public-parameters server, three admission signers, admission coordinator, three ownership validators, three owner map assigners, one owner host with four slot workers |
| B | corpus replica, trunk homes, reference worker |

```mermaid
flowchart LR
    L[Learners]
    subgraph A[Host A]
        R[Relays]
        PP[Public parameters]
        AC[Admission coordinator]
        CO[Canon origin]
        CS[Control store]
        V[Signers validators owner host]
    end
    subgraph B[Host B]
        CR[Canon replica]
        TH[Trunk homes]
        RW[Reference worker]
    end
    L --> R
    L --> PP
    L --> AC
    L --> CO
    L --> CR
    TH --> R
    CR --> CO
    V --> CS
```

The one-machine profile runs every role of both columns on `127.0.0.1`.

## Ports

Seven ports are derived from one base. `prodshape_ctl.py template --port-base` records the base in the work directory and every later command reads it there (`ports_of` in [prodshape_ctl.py](../../../ops/launch/fine3/prodshape_ctl.py)). The default base is 9600. Two runs on one machine need two bases.

| Role | Port | Default | Binds | Protocol | Learners connect |
|---|---|---|---|---|---|
| Canon origin | base | 9600 | `0.0.0.0` | HTTPS | yes |
| Canon replica | base + 1 | 9601 | `0.0.0.0` | HTTPS | yes |
| Admission signers | base + 101 to 103 | 9701 to 9703 | `127.0.0.1` | HTTP | no |
| Admission coordinator | base + 110 | 9710 | `0.0.0.0` | HTTP | yes |
| Public-parameters server | base + 120 | 9720 | `0.0.0.0` | HTTPS | yes |

Other ports are not derived from the base:

| Role | Where the port is recorded | Learners connect |
|---|---|---|
| Relays | `discovery_port` and `backbone_port` of each entry of `relays_meta` in `cluster_info.json`, allocated by `finalize` | yes |
| Control store voters | `endpoints` in `etcd_info.json`; HTTPS with mutual TLS from the run's CA | no |
| Trunk homes | `status_port` of each home in `trunk_home_config.json`; read on `127.0.0.1` | no |

A firewall in front of the trusted hosts must admit learners to the relay ports, the two canon ports, the coordinator port and the public-parameters port. Nothing else needs to be open to them. Learners accept no inbound connection.

Every address that appears in a URL given to learners must be in `prepare --tls-san-ips`, or the server certificates will not match.

## Key placement

| Key | Where it is made | Where it may be |
|---|---|---|
| Root seed | `prepare`, on the ceremony host | `keys/root.seed` in the work tree of the ceremony host. Never copied by `sync`. |
| Root public key | `prepare` | Copied by `prodshape_ctl.py pins` to a pin directory outside the work tree, read-only. Every trusted role starts from that copy. |
| Run CA private key | `prepare --run-pki` | `pki/tls_ca.key` on the ceremony host. Never copied by `sync`. |
| Validator seeds | `launch_common.py init-validator`, one directory per validator | On that validator's host only. The file `<id>.pub.json` is the only part the ceremony host needs. |
| Revocation operator and coordinator seeds | off the ceremony host | Only the `.pub` files go to `prepare`. The coordinator process reads its own seed. |
| Owner host key | `prodshape_ctl.py owner-host-key` | On the owner host. Its public key is listed in `owner_hosts_allowed.txt`. |
| Learner identity keys | on each learner | Never on a trusted host. |

Rules the code enforces:

- A pin path inside the work tree is refused (`REFUSED_UNTRUSTED_ROOT_KEY_PATH`). A role started without a pin is refused (`REFUSED_MISSING_PINNED_ROOT_KEY`). A pin directory that already holds another run's key is refused (`REFUSED_ROOT_PIN_MISMATCH`).
- An admission signer refuses a validator directory that holds more than one seed.
- `finalize --production` refuses a work tree whose `keys/` directory holds a validator seed or an operator seed (`REFUSED_ONE_HOST_VALIDATOR_KEYS`, `REFUSED_ONE_HOST_OPERATOR_SEEDS`).
- `prodshape_ctl.py sync` copies a fixed list to the second host and refuses a list that names any file in `SYNC_NEVER`.

The reference procedure makes all three validator keys and both off-host keys on host A, in `validator_keys/` and `offhost_keys/`. That is a rehearsal arrangement. A production run makes each on its own host.

## More than two hosts

[inventory.py](../../../ops/launch/fine3/inventory.py) defines the inventory schema `fine3-inventory:1`. It assigns the roles `validator`, `store_voter`, `relay`, `trunk_home`, `corpus_origin`, `corpus_replica` and `learner` to named hosts. `validate_inventory` requires 3 or 5 control store voters, at least 3 relays, at most one corpus origin, and private addresses for trusted hosts unless `vpc_only_control` is false. A host cannot be both a learner and a trusted role unless `strict_role_isolation` is false.

```bash
python -m ops.launch.fine3.fleet_ctl --inventory fleet.json plan
```

`plan` prints the ports, endpoints and trunk home map the planner derives. `launch_common.py prepare --inventory` takes relay hosts from the same file. The inventory has no role for owner hosts, the admission coordinator, the public-parameters server or the reference worker.

State of the multi-host path:

- `prodshape_ctl.py` does not read an inventory. Its `start` runs a role on the host where it is invoked.
- `fleet_ctl.py prepare` refuses an inventory that contains validator hosts.

## Four-host pilot

The [fleet planner](../../../ops/launch/fine3/fleet/fleetctl.py) uses a separate inventory format,
`fine3-fleet-inventory:1`. The [pilot inventory](../../../ops/launch/fine3/fleet/inventories/pilot_four_hosts.json)
places 16 relay processes and 24 trunk homes across four trusted hosts, with a separate corpus host.
It caps admission at 16 learners. All three voters share a host, so losing that host loses quorum.

Copy the example to `pilot.json`. Replace the example addresses, host names, user names and paths.
Supply distinct public keys for revocation and halt/resume from the operator vault. Keep the private keys
off the fleet. Generate the plan locally and review the host assignments before deploying anything.

```bash
python -m ops.launch.fine3.fleet.fleetctl plan --inventory pilot.json --plan-dir ./pilot-plan
```

Once the fleet is provisioned, inspect credential expirations with the [renewal command](../../../ops/launch/fine3/fleet/renew.py).

```bash
python -m ops.launch.fine3.fleet.fleetctl renew --plan-dir ./pilot-plan --list
```

## See also

- [start-ceremony.md](start-ceremony.md)
- [production-shape.md](production-shape.md)
- [day-two.md](day-two.md)
- [Roles and trust](../../concepts/roles-and-trust.md)
- [Threat model](../../security/threat-model.md)
