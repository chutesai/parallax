# Learner messages

The status and refusal messages a volunteer sees, what each means and what to do. Three places carry them: the output of the join command, the supervisor's exit record, and the training log.

## Where to look

| Place | File | Written by |
|---|---|---|
| Join command | its own standard output and error | [learner_join.py](../../../ops/launch/fine3/learner_join.py) |
| Supervisor exit | `<work-dir>/volume/supervisor_exit.json` and the last `parallax-supervisor-exit` line of `volume/logs/supervisor.log` | [supervisor.py](../../../mesh/node_supervisor/supervisor.py) |
| Training | `<work-dir>/volume/logs/rank0.log` | the backend and [canon_stream.py](../../../mesh/data/canon_stream.py) |

The exit record holds `exit_class`, `status_name`, `code` and `phase`. Two number ranges overlap, so read `status_name`, not `code` ([status_codes.py](../../../mesh/node_supervisor/status_codes.py)).

## Join command

| Message | Meaning | Action |
|---|---|---|
| `[learner-join] READY name=... admission=join_fleet` | Identity made, parameters verified, admission record verified and stored. | None. The supervisor starts next. |
| `{"stage": "admission_retry", "http": 429, ...}` (also 503) | The admission coordinator is busy or rate-limiting this address. The request was not processed. | None. The command waits and asks again, up to 300 s in total. |
| `REFUSED_ADMISSION: HTTP 429 after N calls` (also 503) | The coordinator stayed busy past the retry budget. | Run the join command again later. |
| `REFUSED_ADMISSION: {...}` | The coordinator answered and did not admit. The braces hold its reason. | Send the line to the operator. |
| `REFUSED_ADMISSION: the admission reply carries no admission record` | The endpoint said ok without a validator-signed record. Nothing was written. | Check the admission URL with the operator. |
| `trust_root_sha256 mismatch` | The served root key does not match the digest you passed. | Stop. Check the digest and the URL through another channel. |
| `tls_ca_sha256 mismatch: got ..., expected ...` | The served CA does not match the digest you passed. | Same as above. |
| `relay TLS peer cert not issued by Run CA` | The server's certificate is not from the run's CA. | Same as above. |
| `public-params URL must use https://` | `--relay-url` is not an HTTPS address. | Correct the URL. |
| `all public-params relays failed: ...` | No `--relay-url` could be fetched and verified. Each cause is listed. | Check the network and the URLs. |
| `REFUSED_UNTRUSTED_GENESIS`, `REFUSED_MISSING_GENESIS` | The served genesis is absent or fails verification under the root key. | Tell the operator. |
| `REFUSED_BUNDLE: ...` | A `--bundle-tar` archive holds a link, a path outside the target, or a file whose SHA-256 differs from its manifest. | Get the archive again from the operator. |
| `REFUSED_POLICY: --admission-stub ... FORBIDDEN on production runs` | A test switch was used on a production run. | Remove `--admission-stub` and unset `MESH_ADMISSION_STUB`. |
| `REFUSED_BINARY_TOO_OLD` | The sidecar binary cannot read this run's genesis version. | Rebuild the sidecar from the run's commit; see [install.md](install.md). |

## Supervisor exit

| `status_name` | Code | Meaning | Action |
|---|---|---|---|
| `OK` | 0 | Stopped on request. | None. |
| `CONFIG` | 36 | The local setup is unusable: less than 1 GiB free on the volume, a key file with the wrong mode, or a bad option. | Read the `CONFIG:` line in `supervisor.log` and fix the cause. |
| `RANK_FAILED` | 37 | The training process ended or could not start. | Read the end of `rank0.log`. Start the learner again. If it repeats, send both logs to the operator. |
| `SIDECAR_EXIT` | 38 | The sidecar ended. | Read `volume/logs/pxp2p.log`. Start the learner again. |
| `SEQ_STATE_LOST` | 21 | `node.seq`, `join.seq` or `launch_generation` is missing, unreadable or invalid. | Do not rebuild the files by hand. Use a new work directory and join again. |
| `BINARY_TOO_OLD` | 25 | The sidecar is older than the run's genesis version. | Rebuild the sidecar. |
| `TIMEOUT` | 22 | The first contact with the relays did not finish before the boot deadline. | Check outbound connectivity. Start again. |
| `UNREACHABLE`, `HANDSHAKE_FAILED` | 10, 11 | No relay could be reached, or the connection could not be set up. | Check outbound connectivity and the relay addresses. |
| `CERT_MISSING`, `CERT_INVALID`, `CERT_PEER_MISMATCH`, `ROLE_REFUSED` | 12 to 15 | A certificate or role check at first contact failed. | Join again from a clean work directory. If it repeats, tell the operator. |
| `RECORD_REJECTED`, `WITHHELD`, `HEAD_UNACCEPTABLE`, `HEAD_EQUIVOCATION`, `DIVERSITY_UNMET` | 16 to 20 | What the relays served at first contact failed the learner's checks. | Tell the operator. This is a fault on the trusted side or an attack. |
| `INTERNAL` | 24 | An unclassified error. | Send `supervisor.log` to the operator. |

A refused join exits with the name of the refusal from `DynStatus` in [status.py](../../../mesh/wire/status.py). The common ones:

| `status_name` | Meaning | Action |
|---|---|---|
| `TOKEN_REJECTED` | The admission record was not accepted, for example because it expired. | Run the join command again to get a new record. |
| `REVOKED` | The operator revoked this learner's admission. | Ask the operator. |
| `WRONG_RUN` | The token or record belongs to another run. | Use a new work directory for this run. |
| `RELAY_BUSY`, `RATE_LIMITED` | The relay is loaded. | Start again later. |

## Training log

| Line or status | Meaning | Action |
|---|---|---|
| `NATIVE_TRAIN_STEP {...}` | One training step finished. | None. |
| `RETRY_UNAVAILABLE`, `RETRY_NOT_LEADER`, `UNKNOWN_COMMIT`, `HEAD_STALE`, `HEAD_BELOW_FLOOR` on a grant request | The relay could not answer yet: a leader change or a relay catching up. | None. The learner asks again by the rule in [grant_retry.py](../../../mesh/participant/grant_retry.py). |
| `RELAY_BUSY`, `RATE_LIMITED`, `PENDING`, `REFUSED_DEADLINE` on a grant request | The trusted side is loaded. | None. The learner waits longer before it asks again. |
| `REFUSED_CAPACITY` when asking for a grant | The grant authority issued no work to this learner for capacity reasons. | Tell the operator if the learner then ends with `RANK_FAILED`. |
| `CANON_GRANT_PERSISTENT_ERROR_ALARM` | Grant requests have failed for a sustained time. | Check the network. If other learners report it too, the operator has an outage. |
| `CANON_HTTP_PERSISTENT_ERROR_ALARM category=auth_refused` | A canon server answers 401 or 403 to block requests. | Tell the operator. |
| `CANON_HTTP_PERSISTENT_ERROR_ALARM category=http_error`, `CANON_DATA_SERVER_UNREACHABLE_ALARM` | Canon servers return errors or cannot be reached. | Check the network. The learner keeps trying. |
| `LEGACY_EXPERT_RELAY_DEGRADED` | The expert lane's work after this training step raised an error. Training goes on. | None unless it repeats at every step; then tell the operator. |

## See also

- [join.md](join.md)
- [stop.md](stop.md)
- [Refusal codes](../../reference/refusal-codes.md)
- [Outages and takeover](../../concepts/outages-and-takeover.md)
