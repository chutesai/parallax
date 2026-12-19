#!/usr/bin/env bash
# Participant image builder. Ruling 11: refuse Darwin before any builder invocation.
set -euo pipefail

if [ "$(uname -s)" = "Darwin" ]; then
    echo "participant image build refused on Darwin" >&2
    exit 1
fi

if [ "$(uname -s)" != "Linux" ] || { [ "$(uname -m)" != "aarch64" ] && [ "$(uname -m)" != "arm64" ]; }; then
    echo "participant image build requires Linux ARM64" >&2
    exit 1
fi

# --class selects the baked prod|sim marker. The capacity class of this image
# is spark-gb10-128. The printed stdout line is the OCI manifest digest only.
class="prod"
platform="linux/arm64"
metadata=""
handoff=""
stage_file=""
inputs=""
oci_output=""
tag="${PARALLAX_IMAGE_TAG:-parallax-participant:spark-gb10-128}"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --class)
            if [ "$#" -lt 2 ]; then
                echo "image class must be prod or sim" >&2
                exit 1
            fi
            class="$2"
            shift 2
            ;;
        --class=*)
            class="${1#--class=}"
            shift
            ;;
        --platform)
            platform="$2"
            shift 2
            ;;
        --platform=*)
            platform="${1#--platform=}"
            shift
            ;;
        --metadata-file)
            metadata="$2"
            shift 2
            ;;
        --handoff)
            handoff="$2"
            shift 2
            ;;
        --stage-out)
            stage_file="$2"
            shift 2
            ;;
        --tag)
            tag="$2"
            shift 2
            ;;
        --oci-output)
            oci_output="$2"
            shift 2
            ;;
        --inputs)
            inputs="$2"
            shift 2
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 1
            ;;
    esac
done
case "$class" in
    prod|sim) ;;
    *)
        echo "image class must be prod or sim" >&2
        exit 1
        ;;
esac
case "$platform" in
    linux/arm64) ;;
    *)
        echo "platform must be linux/arm64" >&2
        exit 1
        ;;
esac
if [ -z "${TMPDIR:-}" ] || [ "$TMPDIR" = "/tmp" ] || [ "$TMPDIR" = "/private/tmp" ]; then
    echo "TMPDIR must be the lane scratch directory" >&2
    exit 1
fi
if [ -z "${MESH_CUTLASS_DIR:-}" ]; then
    echo "MESH_CUTLASS_DIR must be a clean CUTLASS v4.3.6 checkout" >&2
    exit 1
fi
if [ -z "$inputs" ]; then
    echo "incomplete: --inputs requires the host's immutable base/compiler/wheel/CUTLASS bundle" >&2
    exit 2
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# Production builds use the measured class closure. The old input/profile
# remains available to explicit sim/library consumers, never as a prod fallback.
if [ "$class" = prod ]; then
    export MESH_SPARK_BUILD_PROFILE=sparkperf4
    dockerfile=Dockerfile.sparkperf4
else
    export MESH_SPARK_BUILD_PROFILE=legacy
    dockerfile=Dockerfile
fi
if [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=all)" ]; then
    echo "incomplete: build requires a clean reviewed source commit" >&2
    exit 2
fi
for output in "$metadata" "$handoff" "$stage_file" "$oci_output"; do
    if [ -n "$output" ] && { [ -e "$output" ] || [ -L "$output" ]; }; then
        echo "build outputs must be fresh: $output" >&2
        exit 2
    fi
done
python3 "$ROOT/ops/build/participant_stage.py" verify-builder
export CARGO_BUILD_JOBS=8 MAX_JOBS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
ctx="$(mktemp -d "$TMPDIR/parallax-participant.XXXXXX")"
dependency_ctx="$(mktemp -d "$TMPDIR/parallax-dependencies.XXXXXX")"
meta="${metadata:-$(mktemp "$TMPDIR/parallax-participant-meta.XXXXXX")}"
stage_out="${stage_file:-$(mktemp "$TMPDIR/parallax-stage-manifest.XXXXXX")}"
context_out="$(mktemp "$TMPDIR/parallax-context-sha.XXXXXX")"
input_out="$(mktemp "$TMPDIR/parallax-inputs.XXXXXX")"
oci="${oci_output:-$ctx.oci.tar}"
cleanup() {
    rm -rf "$ctx"
    rm -rf "$dependency_ctx"
    if [ -z "$metadata" ]; then
        rm -f "$meta"
    fi
    if [ -z "$stage_file" ]; then
        rm -f "$stage_out"
    fi
    rm -f "$context_out"
    rm -f "$input_out"
    if [ -z "$oci_output" ]; then rm -f "$oci"; fi
}
trap cleanup EXIT

python3 "$ROOT/ops/build/participant_stage.py" stage \
    --class-id spark-gb10-128 \
    --image-class "$class" \
    --dest "$ctx" \
    --out "$stage_out"

python3 "$ROOT/ops/build/participant_stage.py" verify-build-inputs \
    --bundle "$inputs" --cutlass "$MESH_CUTLASS_DIR" --dest "$dependency_ctx" --out "$input_out"
cuda_image="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_images"]["CUDA_IMAGE"])' "$input_out")"
uv_image="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_images"]["UV_IMAGE"])' "$input_out")"
rust_image="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_images"]["RUST_IMAGE"])' "$input_out")"

license="$MESH_CUTLASS_DIR/LICENSE.txt"
tag_now="$(git -C "$MESH_CUTLASS_DIR" describe --tags --exact-match HEAD)"
if [ "$tag_now" != "v4.3.6" ]; then
    echo "CUTLASS tag must be v4.3.6" >&2
    exit 1
fi
if [ -n "$(git -C "$MESH_CUTLASS_DIR" status --porcelain --untracked-files=all)" ]; then
    echo "CUTLASS checkout is modified" >&2
    exit 1
fi
if [ ! -f "$license" ] || [ -L "$license" ]; then
    echo "CUTLASS BSD-3-Clause LICENSE is missing" >&2
    exit 1
fi
headers="$MESH_CUTLASS_DIR/include/cutlass"
util_headers="$MESH_CUTLASS_DIR/tools/util/include"
if [ ! -d "$headers" ] || [ ! -d "$util_headers" ]; then
    echo "CUTLASS include tree is missing" >&2
    exit 1
fi
mkdir -p "$ctx/third_party/cutlass/tools/util"
cp -p "$license" "$ctx/third_party/cutlass/LICENSE"
if [ -n "$(find "$MESH_CUTLASS_DIR/include" "$util_headers" -type l -print -quit)" ]; then
    echo "CUTLASS inputs refuse symlinks" >&2
    exit 2
fi
cp -a "$MESH_CUTLASS_DIR/include" "$ctx/third_party/cutlass/include"
cp -a "$util_headers" "$ctx/third_party/cutlass/tools/util/include"
chmod -R a+rX "$ctx/third_party/cutlass"
chmod 0444 "$ctx/third_party/cutlass/LICENSE"

python3 "$ROOT/ops/build/participant_stage.py" context-sha \
    --dest "$ctx" \
    --out "$context_out"

python3 "$ROOT/mesh/node_supervisor/image_context.py" "$ctx"

export SOURCE_DATE_EPOCH=0
find "$ctx" "$dependency_ctx" -exec touch -d @0 {} +

# stdout stays empty until the builder records containerimage.digest.
# --provenance=false and --sbom=false keep that digest on the image manifest.
# Export actual OCI bytes; install with docker load after verification. No push.
docker buildx build \
    --output "type=oci,dest=$oci,rewrite-timestamp=true" \
    --no-cache \
    --platform "$platform" \
    --build-context "package-inputs=$dependency_ctx/build-inputs" \
    --provenance=false \
    --sbom=false \
    --build-arg SOURCE_DATE_EPOCH=0 \
    --build-arg "CUDA_IMAGE=$cuda_image" \
    --build-arg "UV_IMAGE=$uv_image" \
    --build-arg "RUST_IMAGE=$rust_image" \
    --metadata-file "$meta" \
    -f "$ctx/docker/participant/$dockerfile" \
    -t "$tag" \
    "$ctx"

oci_digest="$(python3 "$ROOT/ops/build/participant_stage.py" accept-image \
    --metadata "$meta" --oci "$oci" \
    --stage "$stage_out" \
    --context-sha "$context_out" \
    --build-inputs "$input_out" \
    --valid-from-token 0 \
    ${handoff:+--handoff "$handoff"})"
# Preserve the historical default local installation. Explicit OCI output is
# retained for independent comparisons and can be installed with load-image.
if [ -z "$oci_output" ]; then
    python3 "$ROOT/ops/build/participant_stage.py" load-image \
        --metadata "$meta" --oci "$oci" --tag "$tag" >&2
fi
printf '%s\n' "$oci_digest"
