# Join a run

What the operator gives a volunteer, the one command that joins a machine to a run as a learner, what that command does, and how to tell that the learner is training. Finish [install.md](install.md) first.

## What the operator gives you

Four public values. None is a secret.

| Value | Flag | What it is |
|---|---|---|
| Public-parameters URL | `--relay-url` | an `https://` address that serves the run's root key, CA, genesis and run object; the flag can be repeated |
| Root key digest | `--trust-root-sha256` | SHA-256 of the run's root public key, 64 hex digits |
| CA digest | `--tls-ca-sha256` | SHA-256 of the run's TLS CA certificate, 64 hex digits |
| Admission URL | `--admission-url` | base address of the admission coordinator; when omitted, `admission_url` from the fetched parameters is used |

The operator also names the commit to build from. The two digests must reach you by a channel other than the public-parameters server itself: they are what the fetch is checked against.

## The join command

```bash
mkdir -p /srv/parallax/learner
uv run python -u ops/launch/fine3/learner_join.py \
  --name learner-1 \
  --work-dir /srv/parallax/learner \
  --relay-url https://relay-0.example.net:9720 \
  --trust-root-sha256 <64 hex digits> \
  --tls-ca-sha256 <64 hex digits> \
  --admission-url http://relay-0.example.net:9710 \
  --pxp2p "$PWD/pxp2p/target/release/pxp2p" \
  --run-foreground
```

`--capacity-class` and `--backend` default to the values detected for the operating system (see [requirements.md](requirements.md)). `--repo-root` and `--python-bin` default to this checkout and the running interpreter.

`--run-foreground` runs the supervisor in the terminal until it ends. To run it as a service instead, replace that flag with `--install-service --start-service`. On Linux this installs and starts the systemd user unit `mesh-learner-<name>.service` (`Restart=always`). On macOS it installs and loads the launchd agent `com.mesh.learner.<name>.plist` (`KeepAlive`).

The argument parser is `main` in [learner_join.py](../../../ops/launch/fine3/learner_join.py).

## Cold joins and restarts

Production learners fetch and verify state from the backbone on restart. They do not save or resume local training checkpoints.

`learner_join.py` accepts learner-local options (not sealed in the run object; written to `learner_local_options.json` in the learner's volume) that cut cold-join memory and download size and harden restart:

- `--construct-from-checkpoint`: build the model from the downloaded checkpoint instead of initializing a second copy of the expert banks first.
- `--join-derive-coordinator-banks`: reconstruct the coordinator's expert bank view locally from verified bank objects instead of downloading it separately (falling back to network fetch on any digest mismatch).
- `--join-spill-dir <dir>`: cache repeated manifest chunks on local disk during restore (cleared when restore finishes; allow about 20 GiB at the launch shape).
- `--reuse-verified-expert-banks`: skip re-deriving a bank that was already verified during read-back.
- `--local-ckpt-fallback-previous` applies only to runs with local checkpoints outside production. If the newest local checkpoint cannot be loaded after an abrupt stop, rename it `refused_step_*` and resume from the previous local checkpoint.

Every chunk is still verified against the signed manifest. Without these flags a cold join at the launch shape pulled 55.95 GB on a GB10 over Wi-Fi; with them the estimated download is 23.7 GB by arithmetic (measured on hardware only at the small CPU shape so far, not yet at the launch shape). Production policy allows the sealed export transport `template.join_transport`.

## What the command does

```mermaid
sequenceDiagram
    participant L as Learner
    participant P as Public parameters server
    participant C as Admission coordinator
    participant V as Validators
    participant R as Relays
    L->>L: make identity key on local disk
    L->>P: fetch run parameters over HTTPS
    L->>L: check root key and CA against the two digests
    L->>C: signed admission request
    C->>V: ask each validator to sign
    V-->>C: signatures
    C-->>L: admission record and join token
    L->>L: verify the quorum signatures
    L->>R: supervisor dials out and trains
```

1. Identity. `ensure_local_identity` makes an Ed25519 key at `<work-dir>/volume/node.key` with mode 0600, or reuses the one already there. The private key never leaves the machine.
2. Public parameters. `fetch_and_verify_public_params` in [public_params.py](../../../ops/launch/fine3/public_params.py) fetches over HTTPS, checks the root key and the CA against the two digests, checks that the server's certificate was issued by that CA, and verifies the run object under the root key. The verified files are written to `<work-dir>/trust/`.
3. Admission request. The command writes a request signed with the learner's key and posts it to `<admission URL>/admit`. Answers 429 and 503 mean "come back later"; the command waits and asks again for up to 300 seconds in total (`--admit-retry-budget-s` changes the budget).
4. Admission record. The reply must carry an admission record. `verify_admission_record` in [open_admission.py](../../../mesh/control/open_admission.py) checks the validators' quorum signatures against the keys sealed in the run object, and the learner's own key and class, before anything is kept. Then the record and the join token are written under `<work-dir>`.
5. Supervisor. The command writes the service file and `learner_join_summary.json`, prints one line starting `[learner-join] READY`, and starts the supervisor. The supervisor starts the sidecar and one training process.

## How to tell it is training

All paths are under `<work-dir>/volume/`.

| Sign | Where |
|---|---|
| Lines starting `NATIVE_TRAIN_STEP` with a `loss` value, one per step | `logs/rank0.log` |
| Entries whose `kind` is `update`: a trunk fragment version was installed | `trunk_install_journal.jsonl` |
| No file `supervisor_exit.json` | the supervisor writes it when it ends |

```bash
grep -c NATIVE_TRAIN_STEP /srv/parallax/learner/volume/logs/rank0.log
grep -c '"update"' /srv/parallax/learner/volume/trunk_install_journal.jsonl
```

Both counts must rise over time. A step count that rises while the update count stays at zero means the learner trains and its trunk installs are not arriving; tell the operator.

If the command stops before `READY`, or the supervisor ends, read [messages.md](messages.md).

## See also

- [stop.md](stop.md)
- [messages.md](messages.md)
- [Admission and the run object](../../concepts/admission-and-run-object.md)
- [The training round](../../concepts/training-round.md)
