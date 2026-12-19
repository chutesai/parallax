#!/usr/bin/env bash
set -euo pipefail
: "${SPARK_SLOT_GRANTED:?coordinator slot grant required}"
: "${SPARK_SMOKE_ROOT:?new private scratch root on allocated device}"
: "${CUDA_HOME:?pinned CUDA 13.0 required}"
: "${MESH_CUTLASS_DIR:?clean CUTLASS v4.3.6 checkout required}"
mkdir "$SPARK_SMOKE_ROOT"
python - <<'PY'
import os
from pathlib import Path
p = Path(os.environ['SPARK_SMOKE_ROOT']).resolve()
(p/'spark-smoke-owned').write_text(str(os.getppid()))
PY
cleanup() {
  python - <<'PY'
import os, shutil
from pathlib import Path
p = Path(os.environ['SPARK_SMOKE_ROOT']).resolve()
assert (p/'spark-smoke-owned').read_text() == str(os.getppid())
shutil.rmtree(p)
PY
}
trap cleanup EXIT
export TMPDIR="$SPARK_SMOKE_ROOT" TMP="$SPARK_SMOKE_ROOT" TEMP="$SPARK_SMOKE_ROOT"
cache_root="${SPARK_SMOKE_CACHE_ROOT:-$SPARK_SMOKE_ROOT}"
export TORCH_EXTENSIONS_DIR="$cache_root/extensions" TRITON_CACHE_DIR="$cache_root/triton"
export CUDA_CACHE_PATH="$cache_root/cuda" TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor"
export CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF='expandable_segments:True'
python -m mesh.backends.spark_gb10.tools.build_native --class-id spark-gb10-128 --expected-source-sha256 "${SPARK_EXPECTED_SOURCE_SHA256:?independent package source hash required}" --output "$SPARK_SMOKE_ROOT/native-build.json"
cat "$SPARK_SMOKE_ROOT/native-build.json"
python -m mesh.backends.spark_gb10.smoke --scratch "$SPARK_SMOKE_ROOT/fixture"
