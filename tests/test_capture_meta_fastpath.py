"""Capture reads authoritative (version, checksum) without materialising codes.

Review MFU #1 (2026-08-23): `read_authoritative_state` gathered the full codes
tensor and cloned codes+alphas on every call, but the capture path consumed
only `base_version` and `checksum`. On a checksum-cache hit that was ~452 MB
of pure waste per flowing step, on the training thread, inside `train_ms`.
"""

from pathlib import Path

SRC = Path("mesh/model/federated_relora_async.py").read_text()


def test_capture_path_uses_meta_not_full_state():
    i = SRC.index("def _capture_local_snapshot") if "def _capture_local_snapshot" in SRC else SRC.index("read_authoritative_meta(\n            runtime_index=runtime_index,")
    window = SRC[i - 200 : i + 6000]
    assert "read_authoritative_meta(" in window
    assert "base_checksum=_auth_checksum" in SRC
    assert "base_version=int(_auth_version)" in SRC


def test_fastpath_returns_before_touching_tensors_on_hit():
    i = SRC.index("def read_authoritative_meta")
    body = SRC[i : SRC.index("def read_authoritative_state", i)]
    hit = body.index("checksum_meta_fastpath")
    # no codes gather before the hit-return
    assert "_current_codes_and_alphas" not in body[:hit]
    assert "pack_carry_rows" not in body[:hit]
    assert "return base_version, scale_version, checksum" in body


def test_audit_tick_still_verifies_on_slow_path():
    """The verify-every-N integrity audit must survive the fast path."""
    i = SRC.index("def read_authoritative_meta")
    body = SRC[i : SRC.index("def read_authoritative_state", i)]
    assert "_calls % _verify_every != 0.0" in body
    assert "self.read_authoritative_state(" in body, "miss/audit falls through to full read"


def test_full_read_still_exists_for_fold_consumers():
    """Owner folds DO need codes (current.codes at ~1717/1895); keep it."""
    assert "def read_authoritative_state" in SRC
    assert "current.codes," in SRC
