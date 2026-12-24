# Stop, restart and leave

How to stop a learner, how to start it again with the same identity, what stays on disk, and how to remove a learner for good.

## Stop

How to stop depends on how the join command started the supervisor.

| Started with | Stop with |
|---|---|
| `--run-foreground` | Ctrl-C in that terminal, or `kill <pid>` (SIGTERM) |
| `--install-service --start-service` on Linux | `systemctl --user stop mesh-learner-<name>.service` |
| `--install-service --start-service` on macOS | `launchctl unload ~/Library/LaunchAgents/com.mesh.learner.<name>.plist` |

The supervisor handles SIGTERM and SIGINT: it enters its draining phase, stops the training process and the sidecar, writes `volume/supervisor_exit.json` and exits with code 0 (`run_supervisor` in [supervisor.py](../../../mesh/node_supervisor/supervisor.py)). Do not use `kill -9` unless the process ignores SIGTERM for longer than a minute.

The installed services restart the supervisor when it ends by itself (`Restart=always` on Linux, `KeepAlive` on macOS). A stop through `systemctl` or `launchctl` is not followed by a restart. To keep the Linux unit from starting at the next login as well:

```bash
systemctl --user disable --now mesh-learner-learner-1.service
```

## Restart

Run the same join command again with the same `--work-dir`. A production learner reuses its identity and recovers training state from the backbone. It does not resume a local training checkpoint.

- The identity is reused. `ensure_local_identity` in [learner_join.py](../../../ops/launch/fine3/learner_join.py) opens the existing `volume/node.key` and makes no new key.
- The public parameters are fetched and verified again under the same two digests.
- Admission is requested once more under that key, and the record and token on disk are replaced by the reply.

A learner started as a service does not need the join command to restart: the service runs the supervisor directly with the token already on disk.

```bash
systemctl --user start mesh-learner-learner-1.service
```

One case restarts by design. When the run object seals `outage.no_progress_exit_s`, a training process that makes no progress for that many seconds ends itself with exit code 86 (`NO_PROGRESS_EXIT_CODE` in [canon_stream.py](../../../mesh/data/canon_stream.py)). A service starts it again. A learner in the foreground has to be started again by hand.

## What is kept on disk

Everything is under the work directory.

| Path | Content | Secret |
|---|---|---|
| `volume/node.key` | the learner's Ed25519 identity key, mode 0600 | yes |
| `volume/node.seq`, `volume/join.seq`, `volume/launch_generation` | sequence state of the identity | no |
| `volume/join.token` | the join token from the admission reply, mode 0600 | yes |
| `volume/admit-record.cbor`, `admission_record.cbor` | the validator-signed admission record | no |
| `admission_request.cbor`, `admission.json` | the request sent and a summary of the reply, with `expiry_unix_ms` | no |
| `trust/` | root key, run CA, run object, genesis, `cluster_public.json` | no |
| `volume/logs/` | `supervisor.log`, `pxp2p.log`, `rank0.log` | no |
| `volume/trunk_install_journal.jsonl` | one entry per installed trunk fragment version | no |
| `volume/supervisor_exit.json`, `volume/participant_summary.json` | why and how the last supervisor ended | no |
| `service/` | the rendered systemd unit or launchd agent | no |
| `learner_join_summary.json` | the supervisor command line and environment the join built | no |

Do not delete single files from `volume/`. The supervisor checks the sequence files against the key at start and refuses with `SEQ_STATE_LOST` when one is missing or unreadable; see [messages.md](messages.md).

Back up nothing from the work directory to a shared place: `node.key` and `join.token` are the learner's credentials.

## Leave for good

The launch tooling has no separate leave command for a learner. To leave:

1. Stop the supervisor as above.
2. Remove the installed service file, if any:
   - Linux: `systemctl --user disable mesh-learner-<name>.service`, then delete `~/.config/systemd/user/mesh-learner-<name>.service`.
   - macOS: delete `~/Library/LaunchAgents/com.mesh.learner.<name>.plist` after the `launchctl unload` above.
3. Delete the work directory.

Deleting the work directory destroys the identity key. A later join from the same machine makes a new identity and asks for a new admission.

The operator can also end a learner's admission from the trusted side: the run object seals the keys allowed to revoke (`open_admission.revocation_operator_pubkeys`). A revoked learner is refused with `REVOKED`.

## See also

- [join.md](join.md)
- [messages.md](messages.md)
- [Admission and the run object](../../concepts/admission-and-run-object.md)
- [Outages and takeover](../../concepts/outages-and-takeover.md)
