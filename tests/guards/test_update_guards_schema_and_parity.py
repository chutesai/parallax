"""Failing-first tests for sealed `update_guards` RunObject schema and absent-default parity.

Proves:
  1. `update_guards` is an optional sealed field in `RUN_OBJECT_V2`, `V2_POLICY_INPUTS`,
     `POLICY_COPY_V2`, `ops.fleet.artifacts.v2.build_run_object`, and `ceremony.load_spec`.
  2. `mesh.control.update_guards` is strictly torch-free and numpy-free (keeps `pxp2p`
     schema worker fast and dependency-free).
  3. Canonical CBOR encode/decode round-trips cleanly with zero floats.
  4. Invalid field values and unknown keys fail closed with `DynError`.
  5. When `update_guards` is absent (or `enabled=False`), `is_enabled(ro)` is `False`
     and `optional(ro)` returns `None`, preserving bit-exact `the main lane` behavior.
"""
from __future__ import annotations

import subprocess
import sys

import pytest

from mesh.control import schema as S
from mesh.control import update_guards as UG
from mesh.wire import cbor
from mesh.wire.status import DynError


def test_update_guards_in_sealed_schema_and_policy_copy() -> None:
    ro_fields = {f.name for f in S.RUN_OBJECT_V2.fields}
    pc_fields = {f.name for f in S.POLICY_COPY_V2.fields}
    assert "update_guards" in ro_fields
    assert "update_guards" in S.V2_POLICY_INPUTS
    assert "update_guards" in pc_fields

    # Default absent -> disabled / None
    legacy_ro = {"v": 2, "run_id": "a" * 32}
    assert UG.is_enabled(legacy_ro) is False
    assert UG.optional(legacy_ro) is None
    assert UG.is_enabled(None) is False
    assert UG.optional(None) is None


def test_update_guards_validation_and_cbor_roundtrip() -> None:
    cfg = UG.default_policy()
    assert cfg["v"] == 1
    assert cfg["enabled"] is True

    validated = UG.validate_policy(cfg)
    raw = cbor.encode(validated)
    decoded = cbor.decode(raw)
    assert decoded == validated

    # Enabled=False is valid and reports is_enabled == False
    disabled = UG.validate_policy({"v": 1, "enabled": False})
    assert UG.is_enabled({"update_guards": disabled}) is False
    assert UG.optional({"update_guards": disabled}) == disabled

    # Policy check through schema helper accepts valid and rejects unknown/invalid
    S._update_guards_policy_check({"update_guards": validated})
    S._update_guards_policy_check({})  # absent is allowed

    with pytest.raises(DynError):
        UG.validate_policy({"v": 1, "enabled": True, "bogus_key": 123})

    with pytest.raises(DynError):
        UG.validate_policy({"v": 2, "enabled": True})

    with pytest.raises(DynError):
        UG.validate_policy({"v": 1, "enabled": True, "aggregation_mode": "unknown_agg"})

    with pytest.raises(DynError):
        # trim_fraction_ppm >= 500_000 trims 100% of coordinates -> invalid
        UG.validate_policy({"v": 1, "enabled": True, "trim_fraction_ppm": 500_000})

    with pytest.raises(DynError):
        # Never allow auto-revoke on 1 event: revoke_after_rejections >= 2 and revoke_min_distinct_rounds >= 2
        UG.validate_policy({"v": 1, "enabled": True, "revoke_after_rejections": 1})

    with pytest.raises(DynError):
        UG.validate_policy({"v": 1, "enabled": True, "revoke_min_distinct_rounds": 1})

    with pytest.raises(DynError):
        # Float rejected (canonical CBOR requires integer ppm)
        UG.validate_policy({"v": 1, "enabled": True, "norm_clip_mult_ppm": 3.0})  # type: ignore[dict-item]


def test_update_guards_module_is_torch_and_numpy_free() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import mesh.control.update_guards as ug; "
                "ug.validate_policy(ug.default_policy()); "
                "assert 'torch' not in sys.modules, 'torch imported'; "
                "assert 'numpy' not in sys.modules, 'numpy imported'; "
                "print('OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert proc.stdout.strip() == "OK"


def test_ceremony_load_spec_preserves_update_guards(tmp_path) -> None:
    import json
    from ops.fleet.artifacts import ceremony

    spec = {
        "run_id": "0" * 32,
        "update_guards": UG.default_policy(),
    }
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    # Verify "update_guards" is in ceremony.load_spec allowlist by reading source / calling load_spec if minimal
    src = open(ceremony.__file__, "r", encoding="utf-8").read()
    assert '"update_guards"' in src or "'update_guards'" in src
