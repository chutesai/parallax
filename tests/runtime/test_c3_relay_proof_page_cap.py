"""Review finding C3, the signed term: a relay's page of records never carries more proofs
than fit the response trailer, whatever a caller asks for.

Since the home also signs the term, a proof holds two signatures; a page of 24 (the relay's
own cap) passes the 8 KiB trailer limit a peer accepts, and the caller loses the whole page.
Where record signatures are in use the relay caps a page at RECORD_PROOF_PAGE_MAX.

Real here: the real relay (``serve``) and its trunk home over a real port; the home's
``records_since`` is observed (wrapped, unchanged) for the limit the handler asked it for.
"""
from __future__ import annotations

import socket

import grpc
import pytest
from nacl.signing import SigningKey

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone import trunk_auth as TA
from mesh.runtime.backbone.server import BackboneConfig, serve

RUN = "run-sec-c3-page"


@pytest.fixture()
def relay(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_DYN_LISTEN_HOST", "127.0.0.1")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    ep = f"127.0.0.1:{port}"
    srv, svc = serve(BackboneConfig(region="r0", self_endpoint=ep, peers=(), port=port,
                                    region_endpoints={"r0": ep}, store_path=str(tmp_path / "r0" / "store.sqlite")))
    try:
        yield ep, svc
    finally:
        svc.shutdown()
        srv.stop(grace=0.2)


def _limit_asked(ep, svc, max_records: int) -> int:
    svc._run(RUN)
    home = svc.trunk_home()
    asked = []
    real = home.records_since

    def watching(*a, **kw):
        asked.append(int(kw.get("limit", -1)))
        return real(*a, **kw)

    home.records_since = watching
    try:
        with grpc.insecure_channel(ep) as ch:
            list(pb_grpc.BackboneStub(ch).TrunkFetchVersion(
                pb.TrunkVersionRequest(run_id=RUN, fragment_id=0, since_version=0, max_records=max_records), timeout=10.0))
    finally:
        home.records_since = real
    assert len(asked) == 1
    return asked[0]


def test_with_registered_home_keys_a_page_is_capped_at_what_fits_the_trailer(relay):
    ep, svc = relay
    svc._trunk_auth_verifier = TA.RelayTrunkAuthVerifier(
        require_auth=True, home_pubkeys={0: bytes(SigningKey(b"\x07" * 32).verify_key)})
    assert _limit_asked(ep, svc, 24) == TA.RECORD_PROOF_PAGE_MAX
    assert _limit_asked(ep, svc, 0) == TA.RECORD_PROOF_PAGE_MAX
    assert _limit_asked(ep, svc, 5) == 5


def test_without_record_signatures_the_page_is_as_before(relay):
    ep, svc = relay
    svc._trunk_auth_verifier = TA.RelayTrunkAuthVerifier(require_auth=False)
    assert _limit_asked(ep, svc, 24) == 24
