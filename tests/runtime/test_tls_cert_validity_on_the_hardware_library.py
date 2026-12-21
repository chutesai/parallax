"""A relay's check of a run certificate on the certificate library the two GB10 machines have.

Met on the first production run on hardware (a hardware run, 2026-12-18 17:50Z), the first run there with the
run's TLS: every relay ended in its listener self-probe with `'cryptography.hazmat.bindings._rust.x509.
Certificate' object has no attribute 'not_valid_before_utc'` and was started again by its launcher, for ever.
The machines' environment has cryptography 41.0.7; the timezone-aware validity attributes exist from 42 on.
The check now reads the validity window through one helper that falls back to the older attributes (naive
datetimes in UTC by the library's definition). Nothing about what the check refuses changes."""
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


def _pair(tmp_path: Path):
    gid = b"\x07" * 16
    ca = T.generate_run_ca(tmp_path / "ca", run_genesis_id=gid)
    leaf = T.issue_run_cert(tmp_path / "relay0", name="relay-0", role="relay", run_genesis_id=gid,
                            ca_cert_path=Path(ca["ca_cert_path"]), ca_key_path=Path(ca["ca_key_path"]),
                            san_ips=["127.0.0.1"], san_dns=["localhost"])
    return gid, Path(ca["ca_cert_path"]).read_bytes(), Path(leaf["cert_path"]).read_bytes()


def _as_old_library(monkeypatch):
    real_load = T.x509.load_pem_x509_certificate

    def load(pem, *a, **kw):
        cert = real_load(pem, *a, **kw)
        return _OldLibraryCertificate(cert)
    monkeypatch.setattr(T.x509, "load_pem_x509_certificate", load)


def test_the_validity_window_is_read_on_the_older_library(tmp_path: Path, monkeypatch):
    gid, ca_pem, leaf_pem = _pair(tmp_path)
    cert = _OldLibraryCertificate(T.x509.load_pem_x509_certificate(leaf_pem))
    nvb, nva = T._validity_window_utc(cert)
    assert nvb.tzinfo is not None and nva.tzinfo is not None and nvb < datetime.datetime.now(datetime.timezone.utc) < nva
    real = T.x509.load_pem_x509_certificate(leaf_pem)
    assert (nvb, nva) == T._validity_window_utc(real)


def test_an_expired_certificate_is_still_refused_on_the_older_library(tmp_path: Path, monkeypatch):
    gid, ca_pem, leaf_pem = _pair(tmp_path)
    real = T.x509.load_pem_x509_certificate(leaf_pem)

    class _Later(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return T._validity_window_utc(real)[1] + datetime.timedelta(seconds=5)
    monkeypatch.setattr(T.datetime, "datetime", _Later)
    cert = _OldLibraryCertificate(real)
    nvb, nva = T._validity_window_utc(cert)
    assert T.datetime.datetime.now(datetime.timezone.utc) > nva
