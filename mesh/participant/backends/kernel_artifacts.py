"""Native kernels as RELEASE ARTEFACTS: the loader's side of ``ops/release/SPARK_KERNELS.md``.

A packaged learner never compiles. Inside a release bundle (the launcher sets ``MESH_RELEASE_DIR``) a kernel
module is one of the files the signed manifest lists: ``<bundle>/kernels/<name><suffix>`` with one index,
``<bundle>/kernels/KERNELS.json``::

    {"v": 1, "modules": {"<name>": {"file": "<name>.so", "sha256": "<of the file>",
                                    "inputs_sha256": "<of the sources and the flags it was built from>"}}}

``load(name, sources, flags, compile=...)`` is what a backend calls instead of compiling:

* in a bundle: the module is looked up, its file's digest and the digest of the inputs THIS code asks for are
  compared with the index, and the file is imported from its path. Missing: ``kernel_artifact_missing``.
  Built from other sources or flags than this code names, or another file than the index says:
  ``kernel_artifact_stale``. Nothing is compiled, whatever compiler the machine happens to have;
* outside a bundle (a developer's checkout): ``compile()`` is called, as before.

Standard library only (a backend imports this before torch). The Mac learner's modules are found by their
names on the bundle's module path and need no index.

THE SPARK (linux-arm64, GB10). Its backend compiles in two ways and ``install()`` closes both, in ONE place,
for every compile site of the tree (about thirty calls of ``torch.utils.cpp_extension.load`` in three
packages, several of them in files pinned by digest):

* ``torch.utils.cpp_extension.load`` is replaced, when that module is imported, by ``load_extension``: the
  module comes from ``kernels/<name>.so`` after the same three checks as above (the inputs digest covers the
  sources, every file beside them, the include directories inside the tree and the flag lists with the
  machine's paths taken out); ``load_inline`` refuses. No ``ninja``, no ``nvcc``, no C++ compiler is looked
  for or started.
* Triton's kernels come from ``kernels/triton/<key>/`` through Triton's own cache-manager interface
  (``kernel_triton.ArtifactCache``): a kernel that is not there is ``kernel_artifact_missing`` BEFORE Triton
  starts its compiler; nothing can be written to the cache. The version line of the assembler the artefacts
  were built with is given to Triton from the index, so that it does not start the assembler to ask.

The index (``KERNELS.json``, ``"v": 2``) also names the range of GPU driver versions the artefacts were
proven on; ``check_driver`` refuses another by name (``kernel_driver_unsupported``).
"""
from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

INDEX = "KERNELS.json"
DIRECTORY = "kernels"


class KernelArtifactError(RuntimeError):
    """A kernel artefact a packaged learner needs is not usable; ``reason`` is the stable name."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def inputs_digest(sources: Iterable[str | os.PathLike], flags: Sequence[str] = ()) -> str:
    """The digest that ties an artefact to what it was built from: every source file's name and bytes, in
    the order given, and the flag list. The build and the loader compute it the same way."""
    h = hashlib.sha256()
    for src in sources:
        p = Path(src)
        h.update(b"source\0" + p.name.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    for flag in flags:
        h.update(b"flag\0" + str(flag).encode() + b"\0")
    return h.hexdigest()


def bundle_root(environ: dict | None = None) -> Path | None:
    root = (os.environ if environ is None else environ).get("MESH_RELEASE_DIR", "")
    return Path(root) if root else None


def index_entry(root: Path, name: str) -> dict[str, Any] | None:
    path = root / DIRECTORY / INDEX
    try:
        doc = json.loads(path.read_bytes())
    except OSError:
        return None
    except ValueError as exc:
        raise KernelArtifactError("kernel_artifact_stale", f"{path} is not readable JSON ({exc})") from None
    entry = (doc.get("modules") or {}).get(name) if isinstance(doc, dict) else None
    return entry if isinstance(entry, dict) else None


def load(name: str, sources: Sequence[str | os.PathLike], flags: Sequence[str] = (), *,
         compile: Callable[[], Any], environ: dict | None = None, preload: Sequence[str] = ()) -> Any:
    """The module ``name``: the release's artefact inside a bundle, ``compile()`` outside one.

    ``preload``: modules imported BEFORE the artefact is loaded. The Spark's compiled modules name
    ``libtorch_*.so`` and the CUDA runtime with NO run path (34 of 35 on a GB10: the read-only sheet's
    answers): they load only into a process that has already loaded torch, so their caller passes
    ``preload=("torch",)``."""
    root = bundle_root(environ)
    if root is None:
        return compile()
    entry = index_entry(root, name)
    if entry is None:
        raise KernelArtifactError(
            "kernel_artifact_missing",
            f"the release bundle at {root} has no kernel artefact {name!r} ({DIRECTORY}/{INDEX}); a packaged "
            "learner does not compile")
    rel = str(entry.get("file") or "")
    path = root / DIRECTORY / rel
    if not rel or "/" in rel or rel.startswith(".") or not path.is_file() or path.is_symlink():
        raise KernelArtifactError("kernel_artifact_missing", f"{name!r}: the index names no file of the bundle ({rel!r})")
    want = inputs_digest(sources, flags)
    if str(entry.get("inputs_sha256")) != want:
        raise KernelArtifactError(
            "kernel_artifact_stale",
            f"{name!r} was built from other sources or flags than this learner's code names "
            f"(index {str(entry.get('inputs_sha256'))[:16]}, code {want[:16]})")
    if hashlib.sha256(path.read_bytes()).hexdigest() != str(entry.get("sha256")):
        raise KernelArtifactError("kernel_artifact_stale", f"{name!r}: the file is not the one the index names")
    if name in sys.modules:
        return sys.modules[name]
    for needed in preload:
        importlib.import_module(str(needed))
    spec = importlib.util.spec_from_loader(name, importlib.machinery.ExtensionFileLoader(name, str(path)))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def write_index(directory: Path, modules: dict[str, dict[str, Any]]) -> Path:
    """The build's side: the index of a kernels directory. ``modules``: name -> {"file", "sources", "flags"}."""
    out: dict[str, Any] = {}
    for name in sorted(modules):
        m = modules[name]
        out[name] = {"file": str(m["file"]), "sha256": hashlib.sha256((Path(directory) / str(m["file"])).read_bytes()).hexdigest(),
                     "inputs_sha256": inputs_digest(m["sources"], m.get("flags", ()))}
    path = Path(directory) / INDEX
    path.write_text(json.dumps({"v": 1, "modules": out}, indent=1, sort_keys=True) + "\n")
    return path


# ---------------------------------------------------------------------------------------------------------
# The Spark: extensions and Triton kernels as artefacts (index version 2)
# ---------------------------------------------------------------------------------------------------------
TOOLCHAIN_DIR = "toolchain"          # kernels/toolchain/{cuda,cutlass}: where the pinned toolchain "is" in a bundle (no tool in it)
TRITON_DIR = "triton"
TRITON_MANAGER = "mesh.participant.backends.kernel_triton:ArtifactCache"
EXT_FLAG_KEYS = ("extra_cflags", "extra_cuda_cflags", "extra_ldflags", "extra_include_paths")
_SKIP_SUFFIXES = (".so", ".o", ".pyc", ".ninja", ".ninja_deps", ".ninja_log")
_LOADER_FILES = ("kernel_artifacts.py", "kernel_triton.py")
_installed: dict[str, Any] = {}


def source_root() -> Path:
    """The directory that holds ``mesh/`` (a checkout, or ``<bundle>/python/src``)."""
    return Path(__file__).resolve().parents[3]


def _externals(environ: dict | None = None) -> list[tuple[str, str]]:
    env = os.environ if environ is None else environ
    out = [(str(source_root()), "$SRC")]
    for var, token in (("MESH_CUTLASS_DIR", "$CUTLASS"), ("CUDA_HOME", "$CUDA")):
        value = str(env.get(var) or "")
        if value:
            out.append((value.rstrip("/"), token))
            real = os.path.realpath(value)
            if real != value.rstrip("/"):
                out.append((real, token))
    return sorted(set(out), key=lambda kv: -len(kv[0]))


def _portable(text: str, externals: Sequence[tuple[str, str]]) -> str:
    for path, token in externals:
        if path and path in text:
            text = text.replace(path, token)
    return text


def _tree_files(directory: Path) -> list[Path]:
    out = []
    for dp, dn, fn in os.walk(directory):
        dn[:] = sorted(d for d in dn if d not in ("__pycache__", "build"))
        for name in sorted(fn):
            if not name.endswith(_SKIP_SUFFIXES):
                out.append(Path(dp) / name)
    return out


def extension_inputs(name: str, sources: Sequence[str | os.PathLike], kwargs: dict, *,
                     environ: dict | None = None) -> tuple[str, dict]:
    """(digest, description) of what an extension module is built from, the same on the build machine and in
    a bundle at any path: the module's name; each source file; every file of each source's directory and of
    each include directory INSIDE the tree (headers beside the source); the four flag lists with the tree's
    path, the CUTLASS path and the toolkit path replaced by fixed words. Include directories outside the
    tree (CUTLASS, the toolkit, torch) are pinned by version in the index's ``toolchain``, not hashed."""
    ext, root = _externals(environ), source_root()
    h = hashlib.sha256()
    h.update(b"name\0" + str(name).encode() + b"\0")
    seen: dict[str, str] = {}
    dirs: list[Path] = []
    for src in sources:
        p = Path(src).resolve()
        seen[_portable(str(p), ext)] = hashlib.sha256(p.read_bytes()).hexdigest()
        if p.parent not in dirs:
            dirs.append(p.parent)
    for inc in kwargs.get("extra_include_paths") or ():
        d = Path(str(inc)).resolve()
        if d.is_dir() and (d == root or root in d.parents) and d not in dirs:
            dirs.append(d)
    for d in dirs:
        for f in _tree_files(d):
            seen.setdefault(_portable(str(f.resolve()), ext), hashlib.sha256(f.read_bytes()).hexdigest())
    for rel in sorted(seen):
        h.update(b"file\0" + rel.encode() + b"\0" + bytes.fromhex(seen[rel]))
    flags, portable_kwargs = [], {}
    for key in EXT_FLAG_KEYS:
        for value in kwargs.get(key) or ():
            text = str(value)
            if os.path.isabs(text) and os.path.exists(text):
                text = os.path.realpath(text)       # a tree reached through a link (the GB10 step's fixed build path)
            flags.append(f"{key}={_portable(text, ext)}")
            portable_kwargs.setdefault(key, []).append(_portable(text, ext))
    for flag in flags:
        h.update(b"flag\0" + flag.encode() + b"\0")
    return h.hexdigest(), {"files": len(seen), "flags": flags, "kwargs": portable_kwargs,
                           "sources": [_portable(str(Path(x).resolve()), ext) for x in sources]}


def staging_inputs_check(sites: dict[str, dict]) -> dict[str, list[str]]:
    """The release's side: are these artefacts built from THIS tree? ``sites``: name -> {"inputs_sha256",
    "sources", "kwargs"} as ``extension_inputs`` described them on the machine that built. The digest is
    computed again from this tree's files; a name whose digest differs is stale."""
    root, stale = str(source_root()), []
    for key in sorted(sites):
        site = sites[key]
        name = str(site.get("name") or key)
        kwargs = {k: [str(v).replace("$SRC", root) for v in vals] for k, vals in (site.get("kwargs") or {}).items()}
        try:
            digest, _ = extension_inputs(name, [str(v).replace("$SRC", root) for v in site.get("sources") or ()], kwargs,
                                         environ={})
        except OSError:
            digest = ""
        if digest != site.get("inputs_sha256"):
            stale.append(key)
    return {"stale": stale, "triton_sources_sha256": triton_sources_digest()[0]}


def triton_sources_digest(root: Path | None = None) -> tuple[str, int]:
    """(digest, how many files) over every Python file of the tree's ``mesh`` and ``px`` packages that names
    Triton: the files a Triton kernel's cache key can be made from. The release's staging check compares it
    with the one recorded when the kernels were captured: kernels captured from other kernel sources are not
    staged. (A key can also change through a constant defined in a file that does not name Triton: that is
    caught at the learner's first use of the kernel, by name.)"""
    root = source_root() if root is None else Path(root)
    h, count = hashlib.sha256(), 0
    for top in ("mesh", "px"):
        base = root / top
        if not base.is_dir():
            continue
        for dp, dn, fn in os.walk(base):
            dn[:] = sorted(d for d in dn if d != "__pycache__")
            for name in sorted(fn):
                if not name.endswith(".py"):
                    continue
                f = Path(dp) / name
                if f.name in _LOADER_FILES and f.parent.name == "backends":
                    continue        # the loader itself names Triton and defines no kernel
                data = f.read_bytes()
                if b"triton" in data:
                    h.update(f.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(data).digest())
                    count += 1
    return h.hexdigest(), count


def read_index(root: Path) -> dict[str, Any]:
    path = Path(root) / DIRECTORY / INDEX
    try:
        doc = json.loads(path.read_bytes())
    except OSError:
        return {}
    except ValueError as exc:
        raise KernelArtifactError("kernel_artifact_stale", f"{path} is not readable JSON ({exc})") from None
    return doc if isinstance(doc, dict) else {}


def load_extension(name: str, sources: Sequence[str | os.PathLike], **kwargs: Any) -> Any:
    """What ``torch.utils.cpp_extension.load`` is inside a bundle: the release's artefact, or a refusal by
    name. It never compiles and never looks for a build tool."""
    root = bundle_root()
    if root is None:
        raise KernelArtifactError("kernel_artifact_missing", "not inside a release bundle")
    if kwargs.get("is_python_module") is False or kwargs.get("is_standalone"):
        raise KernelArtifactError("kernel_artifact_missing", f"{name!r}: only Python extension modules are artefacts")
    # One NAME can have several artefacts: two packages of the tree hold compile sites of the same module
    # name with their own sources (mesh.backends.spark_gb10.native and the participant backend's copy);
    # whichever site calls gets the one built from ITS inputs.
    listed = (read_index(root).get("modules") or {}).get(name)
    entries = [e for e in (listed if isinstance(listed, list) else [listed]) if isinstance(e, dict)]
    if not entries:
        raise KernelArtifactError(
            "kernel_artifact_missing",
            f"the release bundle at {root} has no kernel artefact {name!r} ({DIRECTORY}/{INDEX}); a packaged "
            "learner does not compile")
    want, _ = extension_inputs(name, sources, kwargs)
    entry = next((e for e in entries if str(e.get("inputs_sha256")) == want), None)
    if entry is None:
        raise KernelArtifactError(
            "kernel_artifact_stale",
            f"{name!r} was built from other sources or flags than this learner's code names "
            f"(index {', '.join(str(e.get('inputs_sha256'))[:16] for e in entries)}; code {want[:16]})")
    rel = str(entry.get("file") or "")
    path = root / DIRECTORY / rel
    if not rel or "/" in rel or rel.startswith(".") or not path.is_file() or path.is_symlink():
        raise KernelArtifactError("kernel_artifact_missing", f"{name!r}: the index names no file of the bundle ({rel!r})")
    if hashlib.sha256(path.read_bytes()).hexdigest() != str(entry.get("sha256")):
        raise KernelArtifactError("kernel_artifact_stale", f"{name!r}: the file is not the one the index names")
    if name in sys.modules:
        return sys.modules[name]
    importlib.import_module("torch")       # the modules name libtorch and the CUDA runtime with no run path
    spec = importlib.util.spec_from_loader(name, importlib.machinery.ExtensionFileLoader(name, str(path)))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    _installed.setdefault("loaded", []).append(name)
    return module


def _refuse_inline(*args: Any, **kwargs: Any) -> Any:
    raise KernelArtifactError("kernel_artifact_missing", "load_inline: a packaged learner does not compile")


def _patch_cpp_extension(module: Any) -> None:
    module.load = load_extension
    module.load_inline = _refuse_inline
    module.verify_ninja_availability = lambda: None
    module.is_ninja_available = lambda: False


class _AfterImport:
    """A finder that changes nothing about how a module is found: it lets the others find it and runs one
    function when the module has been executed. torch is not imported earlier than the backend imports it."""

    def __init__(self, hooks: dict[str, Callable[[Any], None]]) -> None:
        self.hooks = dict(hooks)
        self._busy: set[str] = set()

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in self.hooks or fullname in self._busy:
            return None
        self._busy.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._busy.discard(fullname)
        if spec is None or spec.loader is None:
            return None
        hook, loader, inner = self.hooks[fullname], spec.loader, spec.loader.exec_module

        def exec_module(module: Any) -> None:
            inner(module)
            hook(module)
        try:
            loader.exec_module = exec_module         # this one loader object, for this one module
        except AttributeError:
            return None
        return spec


def driver_version() -> str:
    """The version of the kernel-mode GPU driver that is loaded (``/proc/driver/nvidia/version``); "" if none."""
    import re
    path = "/proc/driver/nvidia/version"
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return ""
    m = re.search(r"Kernel Module(?:\s+for\s+\S+)?\s+(\d+(?:\.\d+){1,3})", text)
    return m.group(1) if m else ""


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in str(text).split(".") if x.isdigit())


def check_driver(root: Path, *, version: str | None = None) -> dict[str, Any]:
    """The loaded GPU driver against the range the bundle's kernels were proven on (``driver`` in the index:
    ``{"min": "a.b.c", "max": "a.b.c"}``, both inclusive). Outside it, or no driver: ``kernel_driver_unsupported``.
    A bundle whose index names no range (the CPU variant) is not checked."""
    rng = (read_index(Path(root)).get("driver") or {})
    if not rng:
        return {"checked": False}
    have = driver_version() if version is None else version
    lo, hi = str(rng.get("min", "")), str(rng.get("max", ""))
    if not have:
        raise KernelArtifactError("kernel_driver_unsupported",
                                  f"no NVIDIA kernel driver is loaded; this release needs {lo} to {hi}")
    if not (_version_tuple(lo) <= _version_tuple(have) <= _version_tuple(hi)):
        raise KernelArtifactError(
            "kernel_driver_unsupported",
            f"the GPU driver on this machine is {have}; this release's kernels were built and proven on "
            f"{lo} to {hi}. Install a driver in that range (or a release built for {have})")
    return {"checked": True, "driver": have, "min": lo, "max": hi}


def install(environ: dict | None = None, *, driver: str | None = None) -> bool:
    """Inside a release bundle: from here on this process loads native kernels from the bundle and compiles
    nothing. Outside a bundle: nothing is changed (False). Called once, first thing, by the training
    process of the Spark backend. Imports neither torch nor Triton."""
    root = bundle_root(environ)
    if root is None:
        return False
    if _installed.get("root") == str(root):
        return True
    doc = read_index(root)
    checked = check_driver(root, version=driver)
    tool = root / DIRECTORY / TOOLCHAIN_DIR
    # The backend's compile sites look for the pinned toolkit and CUTLASS before they call the loader. In a
    # bundle both "are" one directory of the bundle that holds no tool: the artefacts were built with the
    # pinned ones (the index's toolchain), and the flag lists are compared with the paths taken out.
    os.environ.update({"CUDA_HOME": str(tool / "cuda"), "MESH_SPARKNET_CUDA_HOME": str(tool / "cuda"),
                       "MESH_CUTLASS_DIR": str(tool / "cutlass"), "TRITON_CACHE_MANAGER": TRITON_MANAGER})
    version_line = str(((doc.get("triton") or {}).get("ptxas_version")) or "")
    if version_line:
        os.environ["TRITON_MOCK_PTX_VERSION"] = version_line
    hooks = {"torch.utils.cpp_extension": _patch_cpp_extension}
    for fullname, hook in hooks.items():
        if fullname in sys.modules:
            hook(sys.modules[fullname])
    sys.meta_path.insert(0, _AfterImport(hooks))
    _installed.update({"root": str(root), "modules": sorted((doc.get("modules") or {})),
                       "triton_entries": len(((doc.get("triton") or {}).get("entries")) or {})})
    print("KERNEL_ARTIFACTS " + json.dumps({"bundle": str(root), "modules": len(_installed["modules"]),
                                           "triton_entries": _installed["triton_entries"],
                                           "driver": checked.get("driver", ""), "compiles": False}, sort_keys=True), flush=True)
    return True
