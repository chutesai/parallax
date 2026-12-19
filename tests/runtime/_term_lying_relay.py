"""A compromised trunk relay: it answers every home's lease call "granted" at ONE term of its
choosing and never asks the control store. Its own process, its own listener; it holds no home
key and no validator key. argv: <term> [stubborn]. Prints ``ADDR host:port``; runs until stdin closes.

Since the third review a home under signed terms names the term the validators granted it
(``x-mesh-trunk-lease-term``) and leads through a relay only at that term. This relay then says
"granted" at whatever term the home names (the answer most useful to somebody who wants two homes
to lead: it lets every home through), unless started ``stubborn``: then it keeps answering its own
number.
"""
from __future__ import annotations

import sys
from concurrent import futures

import grpc

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc


class _Relay(pb_grpc.BackboneServicer):
    def __init__(self, term: int, stubborn: bool = False) -> None:
        self.term = int(term)
        self.stubborn = bool(stubborn)

    def TrunkLease(self, request, context):  # noqa: N802
        term = self.term
        if not self.stubborn:
            for k, v in context.invocation_metadata() or ():
                if str(k).lower() == "x-mesh-trunk-lease-term" and str(v).isdigit():
                    term = int(v)
        return pb.TrunkLeaseGrant(granted=True, reason="granted", term=term, holder_id=int(request.holder_id),
                                  expires_in_s=30.0, home="10.0.0.2:9500", token=f"t{int(request.holder_id)}",
                                  expires_at=0.0, ttl_s=30.0)


def main(argv: list[str]) -> int:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    pb_grpc.add_BackboneServicer_to_server(_Relay(int(argv[0]), stubborn=(len(argv) > 1 and argv[1] == "stubborn")), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    print(f"ADDR 127.0.0.1:{port}", flush=True)
    sys.stdin.read()
    server.stop(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
