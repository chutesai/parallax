"""The check of a trusted caller's client certificate (`check_control_peer_cert`: the validators' admission
signers and coordinator under sealed mtls_control, and the relays' trusted-only methods) on the certificate
library the two GB10 machines have.

Met on the second production run on hardware (a hardware run, 2026-12-19 15:17Z), the first run there with the
admission services on TLS: every admission signer answered its own coordinator's certificate with
`403 REFUSED_MTLS_CONTROL: validator signer: client certificate refused: '...Certificate' object has no
attribute 'not_valid_before_utc'`, so the document's `wait admission` ended NOT_READY and no learner could have
been admitted. The machines have cryptography 41.0.7; the timezone-aware validity attributes exist from 42 on.
The first production run fixed the same reading in the relay's listener check (`_validity_window_utc`); this
check read the attributes directly. Nothing about what the check refuses changes."""
from __future__ import annotations

import datetime
from pathlib import Path

import pytest

from mesh.runtime.backbone import tls as T


class _OldLibraryCertificate:
    """A certificate as cryptography before 42 gives it: no *_utc attributes, naive validity datetimes."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        if name in ("not_valid_before_utc", "not_valid_after_utc"):
            raise AttributeError(f"'Certificate' object has no attribute '{name}'")
        return getattr(self._real, name)

    @property
    def not_valid_before(self):
        return T._validity_window_utc(self._real)[0].replace(tzinfo=None)

    @property
    def not_valid_after(self):
        return T._validity_window_utc(self._real)[1].replace(tzinfo=None)

    def verify_directly_issued_by(self, issuer):
        return self._real.verify_directly_issued_by(getattr(issuer, "_real", issuer))


def _pair(tmp_path: Path, role: str = "admission_coordinator"):
    gid = b"\x07" * 16
    ca = T.generate_run_ca(tmp_path / "ca", run_genesis_id=gid)
    leaf = T.issue_run_cert(tmp_path / "leaf", name="admission-coordinator-client", role=role, run_genesis_id=gid,
                            ca_cert_path=Path(ca["ca_cert_path"]), ca_key_path=Path(ca["ca_key_path"]),
                            san_ips=["127.0.0.1"], san_dns=["localhost"])
    return gid, Path(ca["ca_cert_path"]).read_bytes(), Path(leaf["cert_path"]).read_bytes()


def _as_old_library(monkeypatch):
    real_load = T.x509.load_pem_x509_certificate
    monkeypatch.setattr(T.x509, "load_pem_x509_certificate", lambda pem, *a, **kw: _OldLibraryCertificate(real_load(pem, *a, **kw)))


def test_a_trusted_callers_certificate_is_accepted_on_the_older_library(tmp_path: Path, monkeypatch):
    gid, ca_pem, leaf_pem = _pair(tmp_path)
    role = T.cert_role(leaf_pem)
    _as_old_library(monkeypatch)
    T.check_control_peer_cert(leaf_pem, allowed_roles={role}, ca_cert_pem=ca_pem, expected_run_genesis_id=gid, what="validator signer")


def test_an_expired_certificate_is_still_refused_on_the_older_library(tmp_path: Path, monkeypatch):
    gid, ca_pem, leaf_pem = _pair(tmp_path)
    role = T.cert_role(leaf_pem)
    real = T.x509.load_pem_x509_certificate(leaf_pem)
    after = T._validity_window_utc(real)[1] + datetime.timedelta(seconds=5)

    class _Later(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return after
    _as_old_library(monkeypatch)
    monkeypatch.setattr(T.datetime, "datetime", _Later)
    with pytest.raises(PermissionError, match="outside validity window"):
        T.check_control_peer_cert(leaf_pem, allowed_roles={role}, ca_cert_pem=ca_pem, expected_run_genesis_id=gid, what="validator signer")


def test_another_runs_certificate_is_still_refused_on_the_older_library(tmp_path: Path, monkeypatch):
    gid, ca_pem, leaf_pem = _pair(tmp_path)
    role = T.cert_role(leaf_pem)
    _as_old_library(monkeypatch)
    with pytest.raises(PermissionError, match="bound to another run"):
        T.check_control_peer_cert(leaf_pem, allowed_roles={role}, ca_cert_pem=ca_pem, expected_run_genesis_id=b"\x08" * 16, what="validator signer")
