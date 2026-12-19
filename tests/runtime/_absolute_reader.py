"""A separate reader process for the relay absolute tests.  It holds no key
(trunk reads are public).  It opens ``--streams`` ``TrunkFetchAbsolute`` calls at
once (``--rounds`` times), optionally asking for the compressed form, and prints
one JSON line: how many were served, how many refused, the bytes received.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading

import grpc

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--accept-zstd", type=int, default=0)
    args = ap.parse_args()
    served, refused, nbytes, other = [0], [0], [0], []
    lock = threading.Lock()
    md = (("x-mesh-trunk-accept-zstd", "1"),) if args.accept_zstd else ()

    def one(i: int) -> None:
        got = 0
        try:
            with grpc.insecure_channel(args.endpoint, options=[("grpc.max_receive_message_length", 64 << 20)]) as ch:
                for frame in pb_grpc.BackboneStub(ch).TrunkFetchAbsolute(
                        pb.TrunkAbsoluteRequest(run_id=args.run_id, fragment_id=0, version=-1), timeout=60.0,
                        metadata=md + (("x-mesh-trunk-reader", str(1000 + i)),)):
                    got += len(frame.payload)
            with lock:
                served[0] += 1
                nbytes[0] += got
        except grpc.RpcError as exc:
            with lock:
                if exc.code() == grpc.StatusCode.RESOURCE_EXHAUSTED:
                    refused[0] += 1
                else:
                    other.append(f"{exc.code().name}:{str(exc.details())[:120]}")

    for _ in range(int(args.rounds)):
        threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(int(args.streams))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=90.0)
    print(json.dumps({"served": served[0], "refused": refused[0], "bytes": nbytes[0], "other": other}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
