#!/bin/bash
# Compile the four MLX native modules with the qualified toolchain.
# No installs, no network, no Metal device. The caller supplies CPython 3.14.0.
# nanobind is not kept in this repository: it is taken from the pinned package
# installed in the build interpreter (pip install nanobind==2.15.0).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${FIN_TMP:?private lane scratch required}"
: "${MLX_BUILD_PYTHON:?qualified CPython 3.14.0 environment required}"
: "${MESH_VERIFY_PYTHON:?host interpreter required to pin backend source}"
: "${MLX_EXPECTED_SOURCE_SHA256:?independent complete backend source pin required}"
export TMPDIR="$FIN_TMP" TMP="$FIN_TMP" TEMP="$FIN_TMP"
export PYTHONDONTWRITEBYTECODE=1 MACOSX_DEPLOYMENT_TARGET=27.0
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export SDKROOT="$DEVELOPER_DIR/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.2.sdk"
test -d "$SDKROOT"
test "$(uname -m)" = arm64
jobs="${NATIVE_BUILD_JOBS:-2}"
case "$jobs" in
    ''|*[!0-9]*) echo "native build jobs must be 1..8" >&2; exit 1 ;;
esac
if [ "$jobs" -lt 1 ] || [ "$jobs" -gt 8 ]; then
    echo "native build jobs must be 1..8" >&2
    exit 1
fi
verify_pythonpath="${PYTHONPATH:-}"
unset PYTHONPATH
# PYTHONHOME selects the private 3.14 prefix. The host verifier is a different
# interpreter and must not inherit it.
"$MLX_BUILD_PYTHON" - <<'PY'
import os, sys, importlib.metadata as metadata
assert sys.version_info[:3] == (3, 14, 0), sys.version
assert os.getloadavg()[0] < 12, 'load wait required'
expected = {'mlx': '0.32.2', 'mlx-metal': '0.32.2', 'nanobind': '2.15.0', 'numpy': '2.4.4', 'torch': '2.11.0', 'cmake': '4.1.2'}
for name, version in expected.items():
    try:
        installed = metadata.version(name)
    except metadata.PackageNotFoundError:
        installed = None
    if name == 'nanobind' and installed != version:
        raise SystemExit('refusing to build: nanobind ' + version + ' must be installed in the build '
                         'interpreter (found ' + str(installed) + '); install nanobind==' + version)
    if installed != version:
        raise SystemExit('installed dependency version differs: ' + name)
import sysconfig
if sysconfig.get_config_var('EXT_SUFFIX') != '.cpython-314-darwin.so':
    raise SystemExit('wrong ABI')
PY
env -u PYTHONHOME PYTHONPATH="$verify_pythonpath" "$MESH_VERIFY_PYTHON" - <<'PY'
import hashlib, json, os, pathlib
from mesh.participant.backends.mlx_native.package import TOOLCHAIN, package_manifest, verify_closure
from mesh.runtime.fleet_formats.tensors import pack
verify_closure()
source = hashlib.sha256(pack(package_manifest())).hexdigest()
if source != os.environ['MLX_EXPECTED_SOURCE_SHA256']:
    raise SystemExit('complete backend source pin differs')
path = pathlib.Path(os.environ['FIN_TMP']) / 'toolchain.json'
path.write_text(json.dumps(TOOLCHAIN, sort_keys=True))
PY
"$MLX_BUILD_PYTHON" - <<'PYCLANG'
import subprocess
version = subprocess.check_output(['clang', '--version'], text=True).splitlines()[0]
if 'Apple clang version 21.0.0 (clang-2100.4.1.1)' not in version:
    raise SystemExit('Apple clang pin differs: ' + version)
PYCLANG
mlx_prefix=$("$MLX_BUILD_PYTHON" - <<'PY'
import pathlib, sys
root = pathlib.Path(sys.prefix)
found = sorted(root.rglob('MLXConfig.cmake'))
if len(found) != 1:
    raise SystemExit('MLX cmake config missing: ' + ', '.join(str(path) for path in found))
print(found[0].parent)
PY
)
# A DESTDIR-installed CPython retains its compiled /opt prefix in sysconfig.
# Build against this interpreter's real private prefix, never host /opt files.
py_include=$("$MLX_BUILD_PYTHON" -c 'import pathlib,sys; print(pathlib.Path(sys.prefix)/"include/python3.14")')
py_libdir=$("$MLX_BUILD_PYTHON" -c 'import pathlib,sys; print(pathlib.Path(sys.prefix)/"lib")')
py_lib=$("$MLX_BUILD_PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("LDLIBRARY"))')
test -d "$py_include"
test -f "$py_libdir/$py_lib"
# The version of the installed nanobind was checked against the pin above.
nanobind_dir=$("$MLX_BUILD_PYTHON" -m nanobind --cmake_dir)
if [ ! -f "$nanobind_dir/nanobind-config.cmake" ]; then
    echo "refusing to build: the installed nanobind package has no CMake config at $nanobind_dir" >&2
    exit 1
fi
"$MLX_BUILD_PYTHON" - "$nanobind_dir" <<'PY'
import importlib.metadata as metadata, pathlib, sys
package = pathlib.Path(metadata.distribution('nanobind').locate_file('nanobind')).resolve()
if pathlib.Path(sys.argv[1]).resolve() != package / 'cmake':
    raise SystemExit('refusing to build: nanobind CMake directory is not inside the pinned installed package')
PY
cmake_bin=$(dirname "$MLX_BUILD_PYTHON")/cmake
test -x "$cmake_bin"
build_root="$FIN_TMP/native-build"
native_root="$PWD/mesh/participant/backends/mlx_native/selected/native"
mkdir -p "$build_root/lib"
map_flags="-fdebug-prefix-map=${PWD}=/src -fmacro-prefix-map=${PWD}=/src -fdebug-prefix-map=${FIN_TMP}=/build -fmacro-prefix-map=${FIN_TMP}=/build"
for component in nax_direct_nn macos27/nax_indexed_nn_join macos27/nax_indexed_nt_lora_v1 deferred_seed; do
    name=${component##*/}
    "$cmake_bin" -S "$native_root/$component" -B "$build_root/$name" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
        -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0 -DCMAKE_OSX_SYSROOT="$SDKROOT" -DCMAKE_PREFIX_PATH="$mlx_prefix" \
        -Dnanobind_DIR="$nanobind_dir" \
        -DPython_EXECUTABLE="$MLX_BUILD_PYTHON" -DPython_INCLUDE_DIR="$py_include" \
        -DPython_LIBRARY="$py_libdir/$py_lib" \
        -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$build_root/lib" \
        -DCMAKE_CXX_FLAGS="$map_flags"
    "$cmake_bin" --build "$build_root/$name" --parallel "$jobs"
done
# CMake's BUILD_RPATH points at the toolchain. Bind MLX beside the modules.
mlx_libdir="$(cd "$mlx_prefix/../../../lib" && pwd)"
test -f "$mlx_libdir/libmlx.dylib"
test -f "$mlx_libdir/libjaccl.dylib"
test ! -L "$mlx_libdir/libmlx.dylib"
test ! -L "$mlx_libdir/libjaccl.dylib"
test -f "$mlx_libdir/mlx.metallib"
test ! -L "$mlx_libdir/mlx.metallib"
cp -p "$mlx_libdir/libmlx.dylib" "$build_root/lib/libmlx.dylib"
cp -p "$mlx_libdir/libjaccl.dylib" "$build_root/lib/libjaccl.dylib"
cp -p "$mlx_libdir/mlx.metallib" "$build_root/lib/mlx.metallib"
chmod 755 "$build_root/lib/libmlx.dylib" "$build_root/lib/libjaccl.dylib"
for so in "$build_root/lib/"*.so; do
    install_name_tool -delete_rpath "$mlx_libdir" "$so"
    install_name_tool -add_rpath @loader_path "$so"
    codesign --force --sign - "$so"
done
install_name_tool -add_rpath @loader_path "$build_root/lib/libmlx.dylib"
codesign --force --sign - "$build_root/lib/libmlx.dylib"
"$MLX_BUILD_PYTHON" - "$build_root/lib" "$MLX_EXPECTED_SOURCE_SHA256" "$FIN_TMP/toolchain.json" <<'PY'
import hashlib, json, pathlib, subprocess, sys
import importlib.metadata as metadata
lib = pathlib.Path(sys.argv[1])
allowed = ('/usr/lib/', '/System/', '@executable_path', '@loader_path', '@rpath/')
markers = ('/' + 'Users/', 'mesh-' + 'df2', 'mesh-' + 'df/', 'auto' + 'research', 'mac_' + 'lane/')
for binary in sorted(lib.glob('*.so')) + sorted(lib.glob('*.dylib')):
    if binary.is_symlink():
        raise SystemExit('native library is a symlink')
    listing = subprocess.check_output(['otool', '-l', str(binary)], text=True)
    for line in listing.splitlines():
        stripped = line.strip()
        if not (stripped.startswith('path ') or stripped.startswith('name ')):
            continue
        load_path = stripped.split(' ', 1)[1].split(' (', 1)[0]
        if '..' in load_path.split('/') or any(marker in load_path for marker in markers):
            raise SystemExit('external build path in native load command')
        if not load_path.startswith(allowed):
            raise SystemExit('external build path in native load command')
outputs = {}
for item in sorted(lib.glob('*.so')):
    if item.is_symlink():
        raise SystemExit('native module is a symlink')
    outputs[item.name] = hashlib.sha256(item.read_bytes()).hexdigest()
if len(outputs) != 4 or any(not name.endswith('.cpython-314-darwin.so') for name in outputs):
    raise SystemExit('native module ABI differs: ' + ' '.join(sorted(outputs)))
source = sys.argv[2]
toolchain = json.loads(pathlib.Path(sys.argv[3]).read_text())
prefix = pathlib.Path(sys.prefix).resolve()
dependencies = {}
for name in ('mlx', 'nanobind', 'cmake', 'numpy', 'torch'):
    dist = metadata.distribution(name)
    if dist.version != toolchain[name] or dist.files is None:
        raise SystemExit('installed dependency version differs: ' + name)
    rows, seen = [], set()
    paths = [pathlib.Path(dist.locate_file(entry)) for entry in sorted(dist.files, key=str)]
    if name == 'mlx':
        paths.extend(sorted(prefix.rglob('mlx.metallib')))
    for path in paths:
        if path.is_symlink():
            path = path.resolve()
        if not path.is_file() or path.suffix == '.pyc':
            continue
        try:
            rel = path.resolve().relative_to(prefix).as_posix()
        except ValueError:
            raise SystemExit('dependency outside prefix')
        if rel.startswith('/') or '..' in rel.split('/'):
            raise SystemExit('dependency outside prefix')
        if rel in seen:
            continue
        seen.add(rel)
        blob = path.read_bytes()
        rows.append([rel, len(blob), hashlib.sha256(blob).hexdigest()])
    if not rows:
        raise SystemExit('installed dependency version differs: ' + name)
    dependencies[name] = dict(version=dist.version, files=rows)
if not any(row[0].endswith('mlx.metallib') for row in dependencies['mlx']['files']):
    raise SystemExit('MLX metallib missing')
runtime_libraries = {}
for name in ('libmlx.dylib', 'libjaccl.dylib'):
    blob = (lib / name).read_bytes()
    runtime_libraries[name] = dict(size=len(blob), sha256=hashlib.sha256(blob).hexdigest())
interpreter = pathlib.Path(sys.executable).resolve()
if interpreter.is_symlink() or not interpreter.is_file():
    raise SystemExit('python interpreter must be a regular file')
blob = interpreter.read_bytes()
markers = (b'/' + b'Users/', b'mesh-' + b'df2', b'mesh-' + b'df/', b'auto' + b'research', b'mac_' + b'lane/')
for marker in markers:
    if marker in blob:
        raise SystemExit('python binary contains a research path')
receipt = dict(
    qualification='cpu-native-incomplete',
    source=source,
    toolchain=toolchain,
    outputs=outputs,
    dependencies=dependencies,
    runtime_libraries=runtime_libraries,
    runtime_assets={'mlx.metallib': dict(size=(lib / 'mlx.metallib').stat().st_size,
        sha256=hashlib.sha256((lib / 'mlx.metallib').read_bytes()).hexdigest())},
    python=dict(version='3.14.0', abi='cpython-314', size=len(blob), sha256=hashlib.sha256(blob).hexdigest()),
)
(lib / 'BUILD.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
print(json.dumps(dict(build_receipt=str(lib / 'BUILD.json'), outputs=sorted(outputs))))
PY
