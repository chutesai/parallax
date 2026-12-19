# Volunteer requirements

What one machine needs before it can join a run as a learner: the hardware class, operating system, disk, network and software. Every figure on this page is read from the code linked beside it.

## Hardware classes

A run object lists the capacity classes it admits in `allowed_capacity_classes`. The launch templates in [templates/](../../../ops/launch/fine3/templates/) list two, and `hardware_argv` in [base.py](../../../mesh/participant/backends/base.py) refuses any other class.

| Class | Machine | Operating system | Backend |
|---|---|---|---|
| `spark-gb10-128` | NVIDIA GB10 (DGX Spark) | Linux, arm64 | `cuda` |
| `m5max-128` | Apple Silicon Mac | macOS, arm64 | `mlx-metal` |

`detect_learner_defaults` in [learner_join.py](../../../ops/launch/fine3/learner_join.py) picks `m5max-128` with `mlx-metal` on macOS and `spark-gb10-128` with `cuda` on every other system. It does not probe the hardware. On a machine of another kind the defaults are wrong and the learner fails later.

An operator can cap how many learners of each class a run admits (`open_admission.class_limits`). When a class is at its limit, further learners of that class are refused; see [messages.md](messages.md).

State of the Apple Silicon class: no Mac has completed a training step on the production shape. Step 5 of [install.md](install.md) builds its native modules.

## Memory

The `m5max-128` class has one figure in code: `POLICIES` in [admission.py](../../../mesh/participant/backends/mlx_native/admission.py) requires 100 GiB of available memory before the full-shape smoke run, caps device memory at 96 GiB and keeps 8 GiB in reserve. This tree states no memory figure for `spark-gb10-128`.

## Disk

The supervisor refuses to start when the learner's volume has less than 1 GiB free (`min_free_bytes` in [supervisor.py](../../../mesh/node_supervisor/supervisor.py)). That is a floor for starting. This tree states no sizing figure for model state and checkpoints.

## Network

A learner only dials out. The join command starts the supervisor with `MESH_PX_LISTEN=0` and records `"inbound_ports": []` in its summary file. No port forwarding or public address is needed.

Outbound connections go to addresses the operator runs:

| Destination | Protocol | Learned from |
|---|---|---|
| Public-parameters server | HTTPS | the URL the operator gives |
| Admission coordinator | HTTP | the URL the operator gives, or `admission_url` in the fetched parameters |
| Relays | sidecar transport and gRPC over TLS | `bootstraps` in the fetched parameters |
| Canon servers and replicas | HTTPS | `block_server_urls` in the run object |

The host clock must be synchronized. The supervisor's self-check in [self_check.py](../../../mesh/node_supervisor/self_check.py) reads the clock state and never sets the clock.

## Software

| Item | Requirement | Where it is stated |
|---|---|---|
| Python | 3.10 or newer for the package | [pyproject.toml](../../../pyproject.toml) |
| uv | installs the locked dependencies | [uv.lock](../../../uv.lock) |
| Rust with cargo | builds the sidecar and the Rust kernels | [pxp2p/Cargo.toml](../../../pxp2p/Cargo.toml), [mesh_native/Cargo.toml](../../../mesh_native/Cargo.toml) |
| GB10 native build | Python 3.12, torch 2.12.1+cu130, triton 3.7.1, CUDA 13.0, GCC 12.3.0, CUTLASS v4.3.6, flash-linear-attention 0.5.2 | `PINS` in [build_native.py](../../../mesh/participant/backends/spark_native/build_native.py) |
| Mac runtime | mlx 0.32.2 and mlx-metal 0.32.2 | `preflight_environment` in [native.py](../../../mesh/participant/backends/mlx_native/native.py) |

The GB10 build script checks each pin and stops at the first that differs. CUDA 13.0 is required exactly.

## What a learner never holds

A learner makes its own identity key on its own disk. It receives no private key of the run, no validator key and no control store credential. The operator gives it public values only; [join.md](join.md) lists them.

## See also

- [install.md](install.md)
- [join.md](join.md)
- [Roles and trust](../../concepts/roles-and-trust.md)
- [Push-only learners](../../design/push-only-learners.md)
