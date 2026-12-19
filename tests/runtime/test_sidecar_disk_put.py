"""Sidecar put falls back to the on-disk CAS when /put is absent."""

from __future__ import annotations

import os

from mesh.runtime.fabric.sidecar import Sidecar


def test_get_local_falls_back_to_disk_on_http_500(tmp_path, monkeypatch):
    import io
    from unittest.mock import patch
    import urllib.error

    root = tmp_path / "blocks"
    monkeypatch.setenv("MESH_PX_ROOT", str(root))
    sc = Sidecar("http://127.0.0.1:1")
    payload = b"owner-evidence"
    cid = sc._put_disk(payload)
    err = urllib.error.HTTPError(
        "http://127.0.0.1:1/block", 500, "Internal Server Error",
        hdrs=None, fp=io.BytesIO(b"No such file or directory (os error 2)"),
    )
    with patch("urllib.request.urlopen", side_effect=err):
        assert sc.get_local(cid) == payload


def test_put_falls_back_to_disk_on_http_500(tmp_path, monkeypatch):
    """ae38 relay_d FetchResult: pxp2p /put 500 ENOENT must still CAS
    the blob so trainers can GET /block it."""
    import io
    from unittest.mock import patch
    import urllib.error

    root = tmp_path / "blocks"
    monkeypatch.setenv("MESH_PX_ROOT", str(root))
    sc = Sidecar("http://127.0.0.1:1")
    err = urllib.error.HTTPError(
        "http://127.0.0.1:1/put", 500, "Internal Server Error",
        hdrs=None, fp=io.BytesIO(b"No such file or directory (os error 2)"),
    )
    payload = b"tree-mean-result"
    with patch("urllib.request.urlopen", side_effect=err):
        cid = sc.put(payload)
    assert cid.startswith("blake2b:")
    assert sc.get_local(cid) == payload


def test_disk_put_roundtrip(tmp_path, monkeypatch):
    root = tmp_path / "blocks"
    monkeypatch.setenv("MESH_PX_ROOT", str(root))
    sc = Sidecar("http://127.0.0.1:1")  # nothing listening
    payload = b"fabric-disk-put"
    cid = sc.put(payload)
    assert cid.startswith("blake2b:")
    assert sc.get_local(cid) == payload
    assert os.path.isfile(sc._block_path(cid))
