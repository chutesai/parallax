# Install a learner

The steps that turn a checkout of this repository into a machine that can run the join command: Python dependencies, the sidecar, and the native kernels of the backend. Check [requirements.md](requirements.md) first.

Use the commit the operator names for the run. A sidecar or kernel built from another commit can be refused at start.

## 1. Get the code

```bash
git clone <repository URL> parallax
cd parallax
git checkout <commit of the run>
```

Every later command runs from this directory.

## 2. Install the Python dependencies

```bash
uv sync
```

`uv sync` creates `.venv` from [pyproject.toml](../../../pyproject.toml) and [uv.lock](../../../uv.lock). Run project commands with `uv run`.

## 3. Build the sidecar

The sidecar `pxp2p` is the Rust process that holds the learner's outbound connections to the relays.

```bash
cd pxp2p
cargo build --release
./target/release/pxp2p --parallax-role participant --print-capabilities
cd ..
```

The last command must print `{"genesis_versions":[1,2,3]}`. The supervisor compares that list with the genesis version of the run and refuses to start (`REFUSED_BINARY_TOO_OLD`) when the binary cannot read it (`check_pxp2p_genesis_compatibility` in [production_policy.py](../../../mesh/control/production_policy.py)).

The binary is at `pxp2p/target/release/pxp2p`. Pass that path to the join command with `--pxp2p`. Without the flag the join command reads `PARALLAX_PXP2P`, then falls back to `/opt/parallax/bin/pxp2p`.

## 4. GB10: build the native kernels

On a `spark-gb10-128` machine, [build_native.py](../../../mesh/participant/backends/spark_native/build_native.py) compiles the CUDA extensions from the source in this tree and writes a report.

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export MESH_CUTLASS_DIR=/opt/cutlass
uv run python -m mesh.participant.backends.spark_native.build_native \
  --output spark_native_build.json \
  --expected-source-sha256 <64 hex digits>
```

- `CUDA_HOME` must hold CUDA 13.0. `MESH_CUTLASS_DIR` must be a clean git checkout of CUTLASS at the tag `v4.3.6`.
- One CUTLASS header is replaced by a modified copy kept under `native/cutlass_overrides/` of the backend; [NOTICE.md](../../../mesh/participant/backends/spark_native/NOTICE.md) names the upstream file, version, licence and the change.
- State of the GB10 build, measured on a GB10 machine: the six kernel modules compile from this layout, the override header is found first, and the kernel tests and the full-shape smoke pass. The build command above stops in its preflight when the installed torch or GCC differ from the `legacy` pins (torch 2.12.1+cu130, GCC 12.3.0), and `mesh.backends.spark_gb10.tools.build_native` stops on four source rows of `TUNED_PROVENANCE.json` that do not match their files. The modules were built by running the same preflight with the row check reported instead of raised.
- The kernel binaries are not reproducible by file digest: the compiler writes a token derived from its process id into symbol names, so two builds of one tree differ in the symbol string table only.
- `--expected-source-sha256` is the digest of the backend source that `source_manifest` in [package.py](../../../mesh/participant/backends/spark_native/package.py) computes. The build stops when the tree's digest differs.
- The script stops with a one-line error at the first version pin that differs (Python, torch, triton, flash-linear-attention, CUDA, GCC, CUTLASS).
- `--install-dir <new directory>` copies the built extensions there. The directory must not exist yet.

The report lists each extension with its SHA-256.

## 5. Mac: native modules

[build_native.sh](../../../mesh/participant/backends/mlx_native/build_native.sh) compiles four native modules for the `mlx-metal` backend from the sources under `mesh/participant/backends/mlx_native/selected/native/`. Run it from the repository root.

The script requires four environment variables (`FIN_TMP`, `MLX_BUILD_PYTHON`, `MESH_VERIFY_PYTHON`, `MLX_EXPECTED_SOURCE_SHA256`), a CPython 3.14.0 environment with mlx 0.32.2, the macOS 27.2 SDK and Apple clang 21.0.0.

The build interpreter must have `nanobind==2.15.0` installed. The repository carries no copy of nanobind. The script asks that interpreter for the package's CMake directory and stops with `refusing to build: nanobind 2.15.0 must be installed in the build interpreter` when the version differs. The `mac-build` extra in `pyproject.toml` names the pin.

No Mac has completed a training step on the production shape, so treat this path as unproven.

## 6. Optional: the Rust kernel library

[build_mesh_native.py](../../../scripts/build_mesh_native.py) builds the `mesh_native` crate and installs it as `mesh/native/libmesh_native.so` (Linux) or `.dylib` (macOS).

```bash
uv run python scripts/build_mesh_native.py
```

It runs `cargo build --release --locked`, copies the library into place, loads it through the verifying loader and prints a provenance record. `--offline` passes `--offline` to cargo. `--manifest-out <file>` also writes the record to a file.

A run loads this library only when its run object seals `native_kernels`. The policy table classes that key PROOF-ONLY, so a production run does not use it.

## Check the install

| Check | Expected |
|---|---|
| `uv run python -c "import mesh"` | no output, exit 0 |
| `pxp2p/target/release/pxp2p --parallax-role participant --print-capabilities` | `{"genesis_versions":[1,2,3]}` |
| GB10: the build report | one entry per extension under `binaries` |

## See also

- [requirements.md](requirements.md)
- [join.md](join.md)
- [messages.md](messages.md)
- [Push-only learners](../../design/push-only-learners.md)
