# Parallax

Parallax trains a large sparse mixture-of-experts language model on a public fleet of volunteer machines.
Volunteer learners (NVIDIA GB10 machines and Apple Silicon Macs) are untrusted and push only: each one dials
out to operator-run relays, trains locally, and sends sparse updates and signed evidence. Operator-run trusted
nodes admit learners by validator quorum, merge their updates under guards, and publish model versions that an
independent checker can recompute from signed records.

```mermaid
flowchart LR
  subgraph Volunteers
    L1[Learner + sidecar]
    L2[Learner + sidecar]
  end
  subgraph Operator
    R[Relays]
    CS[Control store]
    V[Validators and admission]
    H[Trunk homes]
    O[Expert owner hosts]
    C[Canon servers]
  end
  L1 -->|dials out| R
  L2 -->|dials out| R
  L1 -->|corpus blocks| C
  R --> CS
  R --> H
  R --> O
  V --> CS
  H -->|fragment versions| R
  O -->|expert versions| R
```

## Status

| | |
| --- | --- |
| Runs today | Every trusted role and two learners, started from the operator procedure on one machine (CPU, small proof shape), training the trunk and the experts. The same roles run on two GB10 machines with a GPU learner. |
| Verified scale | The simulator has run 1,024 simulated learners against real relays, homes and validators. With a relay killed mid-run it passed every check in 8 of 10 runs. On hardware the largest run used two machines. |
| Not done | No production run has been started. The Apple MLX learner has not completed a step on the production shape. Guards layers 3 and 4 have no reference backend. A thousand learners have run only in the simulator. |

## Quick start: volunteer

The operator of a run gives you its public values, which are the public-parameters URL, the admission URL
and two digests. [Joining a run](docs/run/volunteer/join.md) explains each.

```bash
git clone https://github.com/chutesai/parallax && cd parallax
uv sync
(cd pxp2p && cargo build --release)
PYTHONPATH=. uv run python ops/launch/fine3/learner_join.py --name my-learner --work-dir ~/parallax-learner \
  --relay-url https://PARAMS_HOST:PORT --admission-url http://ADMISSION_HOST:PORT \
  --trust-root-sha256 ROOT_DIGEST --tls-ca-sha256 CA_DIGEST --pxp2p pxp2p/target/release/pxp2p --run-foreground
```

## Quick start: operator

A proof run starts every role on one machine from an empty directory. The
[start ceremony](docs/run/operator/start-ceremony.md) gives the ordered procedure and the check after each role.
The four tools below are its steps.

```bash
uv sync --extra dev && (cd pxp2p && cargo build --release) && export PYTHONPATH=.
uv run python ops/launch/fine3/prodshape_ctl.py template --help   # 1. the run template
uv run python ops/launch/fine3/launch_common.py prepare --help    # 2. keys, PKI, corpus seal
uv run python ops/launch/fine3/launch_common.py finalize --help   # 3. model export, run object
uv run python ops/launch/fine3/prodshape_ctl.py start --help      # 4. each role, in order
```

## Repository layout

| Path | Contents |
| --- | --- |
| `mesh/` | The Python package: control plane, learner, relay runtime, homes, guards, model, simulator |
| `ops/launch/fine3/` | Launch tooling: launcher, production-shape helper, learner join, fleet controller |
| `ops/` (other) | Helpers the launch tooling imports |
| `pxp2p/` | The sidecar (Rust): the network process beside every relay and learner |
| `mesh_native/` | Native kernels (Rust) for hashing, signatures and canonical encoding |
| `px/`, `scripts/` | A few modules and checkers the package still imports |
| `tests/` | Tests of the included modules |
| `docs/` | Documentation; builds as a site with `mkdocs.yml` |

## Documentation

- [Documentation index](docs/index.md)
- [Concepts](docs/concepts/roles-and-trust.md) cover roles, the training round, homes, experts, admission and guards
- [Threat model](docs/security/threat-model.md)
- Reference pages list the [sealed keys](docs/reference/sealed-keys.md), the
  [command lines](docs/reference/cli.md) and the [status and refusal codes](docs/reference/refusal-codes.md)

## Tests

```bash
uv sync --extra dev
uv run pytest tests/control/test_halt_resume_key_policy.py -q
```

Run one test file per invocation. Tests that start a control store need an `etcd` binary named by
`DYN_ETCD_BIN`.

## Earlier model

`parallax-8b-lambda` was trained with a predecessor of this system on multi-GPU machines. Its code is not in
this repository. Its [weights](https://huggingface.co/chutesai/parallax-8b-lambda) and
[tech report](https://parallax.chutes.ai/tech-report.pdf) are published separately.

## License

MIT, see [LICENSE](LICENSE). Vendored code under `mesh/third_party/` keeps its own license.
