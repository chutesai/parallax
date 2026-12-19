"""Relay->relay anti-entropy blob fetch (2026-09-04 batch): prefer the peer's
signed nginx URL rewritten onto its VPC address, verify the cid, and fall
back to gRPC FetchBlob (capped at 60 s) when the URL path fails."""
from __future__ import annotations

import hashlib
import io
import urllib.request

import pytest

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone.server import BackboneServicer


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Stub:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.calls: list = []

    def FetchBlob(self, request, timeout=None):
        self.calls.append((request.cid, timeout))
        yield pb.BlobChunk(payload=self.payload, last_chunk=True)


def _cid(payload: bytes) -> str:
    return "b2:" + hashlib.blake2b(payload, digest_size=32).hexdigest()


def test_peer_blob_prefers_vpc_rewritten_signed_url(monkeypatch):
    payload = b"frame-bytes" * 100
    seen: list = []

    def fake_urlopen(url, timeout=None):
        seen.append((url, timeout))
        return _Resp(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    stub = _Stub(b"never-used")
    url = f"http://192.0.2.1:9602/evl/blobs/{_cid(payload)[3:]}?md5=abc&expires=1"
    out = BackboneServicer._evl_fetch_peer_blob(
        stub, "run", _cid(payload), 600.0, url=url, endpoint="10.0.1.1:9500",
    )
    assert out == payload
    assert stub.calls == []  # gRPC never touched
    assert seen and seen[0][0].startswith("http://10.0.1.1:9602/evl/blobs/")
    assert "md5=abc&expires=1" in seen[0][0] and seen[0][1] == 30.0


def test_peer_blob_falls_back_to_grpc_capped_at_60s(monkeypatch):
    payload = b"real" * 50

    def failing_urlopen(url, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)
    stub = _Stub(payload)
    url = f"http://192.0.2.1:9602/evl/blobs/{_cid(payload)[3:]}?md5=x&expires=1"
    out = BackboneServicer._evl_fetch_peer_blob(
        stub, "run", _cid(payload), 600.0, url=url, endpoint="10.0.1.1:9500",
    )
    assert out == payload
    assert stub.calls == [(_cid(payload), 60.0)]


def test_peer_blob_rejects_wrong_bytes_from_url_and_falls_back(monkeypatch):
    good = b"good" * 40
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: _Resp(b"tampered"))
    stub = _Stub(good)
    url = f"http://1.2.3.4:9602/evl/blobs/{_cid(good)[3:]}?md5=x&expires=1"
    out = BackboneServicer._evl_fetch_peer_blob(
        stub, "run", _cid(good), 600.0, url=url, endpoint="10.0.0.9:9500",
    )
    assert out == good and len(stub.calls) == 1


def test_peer_blob_without_url_uses_grpc(monkeypatch):
    payload = b"x" * 10
    stub = _Stub(payload)
    out = BackboneServicer._evl_fetch_peer_blob(stub, "run", _cid(payload), 600.0)
    assert out == payload and stub.calls == [(_cid(payload), 60.0)]
