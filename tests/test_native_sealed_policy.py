"""Tests for Item 1: sealed-parameter-only selection, library provenance, and refuse-to-start."""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pytest

import mesh.native as mesh_native
from mesh.native import _loader


def test_env_vars_cannot_activate_or_redirect_native_library(monkeypatch, tmp_path) -> None:
    """Neither MESH_NATIVE_KERNELS=1 nor MESH_NATIVE_LIB can enable or load a library."""
    fake_lib = tmp_path / "evil_libmesh_native.dylib"
    fake_lib.write_bytes(b"not-a-library")
    monkeypatch.setenv("MESH_NATIVE_KERNELS", "1")
    monkeypatch.setenv("MESH_NATIVE_LIB", str(fake_lib))

    with _loader.sealed_native_policy(None):
        assert mesh_native.native_kernels_enabled() is False
        assert mesh_native.native_kernels_enabled(kernel="trunk_merge") is False
        assert mesh_native.native_kernels_enabled(kernel="wire_auth") is False
        assert mesh_native.native_kernels_enabled(kernel="head_export") is False
        assert _loader.load_lib() is None


def test_loader_has_single_in_tree_install_path() -> None:
    """Loader must only ever look at mesh/native/libmesh_native.{dylib,so}."""
    assert hasattr(_loader, "installed_lib_path")
    assert not hasattr(_loader, "_candidate_lib_paths")
    p = _loader.installed_lib_path()
    assert p.parent == Path(_loader.__file__).resolve().parent
    assert p.name in ("libmesh_native.dylib", "libmesh_native.so")


def test_policy_validation_requires_hash_and_abi_when_enabled() -> None:
    """Enabling native_kernels in a sealed RunObject requires abi_version and a 64-hex hash."""
    # Disabled policy is valid without hash
    off = _loader.validate_native_kernels_policy({"v": 1, "enabled": False})
    assert off["enabled"] is False

    # Enabled without hash must fail closed
    with pytest.raises(ValueError, match="library_sha256"):
        _loader.validate_native_kernels_policy({"v": 1, "enabled": True, "abi_version": 1})

    # Enabled without abi_version must fail closed
    with pytest.raises(ValueError, match="abi_version"):
        _loader.validate_native_kernels_policy({"v": 1, "enabled": True, "library_sha256": "a" * 64})

    # Uppercase or short hash rejected
    with pytest.raises(ValueError):
        _loader.validate_native_kernels_policy({
            "v": 1, "enabled": True, "abi_version": 1, "library_sha256": "A" * 64,
        })
    with pytest.raises(ValueError):
        _loader.validate_native_kernels_policy({
            "v": 1, "enabled": True, "abi_version": 1, "library_sha256": "ab" * 16,
        })

    # Both single hash and per-platform map rejected
    with pytest.raises(ValueError):
        _loader.validate_native_kernels_policy({
            "v": 1,
            "enabled": True,
            "abi_version": 1,
            "library_sha256": "a" * 64,
            "library_sha256_by_platform": {"darwin_arm64": "a" * 64},
        })

    # Valid per-platform policy accepted
    ok = _loader.validate_native_kernels_policy({
        "v": 1,
        "enabled": True,
        "abi_version": 1,
        "library_sha256_by_platform": {"darwin_arm64": "a" * 64, "linux_x86_64": "b" * 64},
    })
    assert ok["enabled"] is True


def test_refuse_to_start_on_missing_wrong_hash_or_wrong_abi(tmp_path) -> None:
    """When sealed native_kernels.enabled=True, missing/wrong-hash/wrong-ABI refuses to start."""
    Err = _loader.NativeKernelPolicyError
    good_policy = {
        "native_kernels": {
            "v": 1,
            "enabled": True,
            "abi_version": _loader.ABI_VERSION,
            "library_sha256": "0" * 64,
        }
    }

    # 1. Missing library file -> refuse to start (never silent fallback)
    missing = tmp_path / "missing_libmesh_native.dylib"
    with mock.patch.object(_loader, "installed_lib_path", return_value=missing):
        with pytest.raises(Err, match="missing"):
            _loader.activate_from_run_object(good_policy)

    # 2. Symlink at install path -> refuse to start
    target = tmp_path / "real.dylib"
    target.write_bytes(b"dummy")
    link = tmp_path / "link.dylib"
    link.symlink_to(target)
    with mock.patch.object(_loader, "installed_lib_path", return_value=link):
        with pytest.raises(Err, match="symlink"):
            _loader.activate_from_run_object(good_policy)

    # 3. Wrong content hash -> refuse to start
    wrong_file = tmp_path / "libmesh_native.dylib"
    wrong_file.write_bytes(b"different-content")
    with mock.patch.object(_loader, "installed_lib_path", return_value=wrong_file):
        with pytest.raises(Err, match="sha256"):
            _loader.activate_from_run_object(good_policy)

    # 4. Wrong sealed ABI version -> refuse to start
    bad_abi = {
        "native_kernels": {
            "v": 1,
            "enabled": True,
            "abi_version": _loader.ABI_VERSION + 1,
            "library_sha256": "0" * 64,
        }
    }
    with pytest.raises(Err, match="ABI"):
        _loader.activate_from_run_object(bad_abi)

    # 5. Library returns mismatched ABI version at runtime -> refuse to start
    import hashlib
    actual_sha = hashlib.sha256(wrong_file.read_bytes()).hexdigest()
    pinned_policy = {
        "native_kernels": {
            "v": 1,
            "enabled": True,
            "abi_version": _loader.ABI_VERSION,
            "library_sha256": actual_sha,
        }
    }
    fake_cdll = mock.MagicMock()
    fake_cdll.mesh_native_abi_version.return_value = _loader.ABI_VERSION + 99
    with (
        mock.patch.object(_loader, "installed_lib_path", return_value=wrong_file),
        mock.patch.object(_loader.ctypes, "CDLL", return_value=fake_cdll),
        mock.patch.object(_loader, "_configure_signatures"),
    ):
        _loader._CDLL_CACHE.clear()
        with pytest.raises(Err, match="ABI"):
            _loader.activate_from_run_object(pinned_policy)


def test_syncer_home_and_relay_refuse_to_start_on_bad_native_hash(tmp_path) -> None:
    """Real trusted-process startup hooks refuse to start on sealed native hash mismatch."""
    from mesh.runtime.backbone import server as bb_server
    from ops.a1 import run_syncer_home as rsh

    bad_ro = {
        # native_kernels is a proof-only key: since the launch policy merge a trusted process refuses a run
        # object that seals it without the proof-run marker before it looks at anything else. With the marker
        # (a proof run, the only kind that may seal the key) the refusal under test is reached.
        "proof_run": True,
        "native_kernels": {
            "v": 1,
            "enabled": True,
            "abi_version": _loader.ABI_VERSION,
            "library_sha256": "f" * 64,
        }
    }

    # Without the marker the same object is refused by the class table (when the tree has one)
    try:
        from mesh.control import production_policy as _PP
    except ImportError:
        _PP = None
    if _PP is not None:
        with pytest.raises(_PP.ProductionPolicyError, match="REFUSED_PROOF_ONLY_KEY"):
            bb_server.serve(bb_server.BackboneConfig(port=0, workers=2),
                            dyn_run_object={k: v for k, v in bad_ro.items() if k != "proof_run"})

    # Relay serve() refuses before binding any port
    cfg = bb_server.BackboneConfig(port=0, workers=2)
    with pytest.raises(_loader.NativeKernelPolicyError):
        bb_server.serve(cfg, dyn_run_object=bad_ro)

    # Syncer home refuses via _activate_native_kernels_or_fail
    with pytest.raises(rsh.HomeError, match="native_kernels"):
        rsh._activate_native_kernels_or_fail(bad_ro)


def test_schema_accepts_native_kernels_field_in_run_object_v2() -> None:
    """RUN_OBJECT_V2 and V2_POLICY_INPUTS include optional sealed `native_kernels`."""
    from mesh.control import schema as S

    field_names = {f.name for f in S.RUN_OBJECT_V2.fields}
    assert "native_kernels" in field_names
    assert "native_kernels" in S.V2_POLICY_INPUTS
    S._native_kernels_policy_check({"native_kernels": {"v": 1, "enabled": False}})
    with pytest.raises(S.DynError):
        S._native_kernels_policy_check({"native_kernels": {"v": 1, "enabled": True}})


def test_sealed_activation_succeeds_with_matching_installed_hash() -> None:
    """When the fixed in-tree library matches the sealed SHA-256 & ABI, activation succeeds."""
    if not _loader.is_available():
        msg = "installed in-tree libmesh_native is missing; build with scripts/build_mesh_native.py"
        if _loader.active_native_policy() is not None:
            pytest.fail(msg)
        pytest.skip(msg)
    pol = _loader.build_sealed_native_policy(trunk_merge=True, wire_auth=True, head_export=False)
    ro = {"native_kernels": pol}
    with _loader.sealed_native_policy(ro):
        assert mesh_native.native_kernels_enabled() is True
        assert mesh_native.native_kernels_enabled(kernel="trunk_merge") is True
        assert mesh_native.native_kernels_enabled(kernel="wire_auth") is True
        assert mesh_native.native_kernels_enabled(kernel="head_export") is False
        assert _loader.active_library_sha256() == pol["library_sha256"]
    # Restored to disabled outside scope
    assert mesh_native.native_kernels_enabled() is False
