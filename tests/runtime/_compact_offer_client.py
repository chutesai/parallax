"""A separate learner process for the compact offer signature tests.  It holds ONE key
(``--seed-file``) and uploads one offer whose frame is in the compact coding.

``honest``        signs the frames it built AND the frames it uploads (what the kit's
                  transport does under the sealed coding).
``no_wire_sig``   signs only the frames it built (a build from before the check, or a
                  caller that hopes the relay expands first).
``swapped_body``  an honest signed header, but ANOTHER compact frame in the body (what a
                  caller that captured a header would send to make the relay expand).
One JSON line: the relay's answer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import grpc
import numpy as np

from mesh.control import open_admission as OA
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone import csrc_compact as cc
from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.backbone import trunk_auth as TA
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.store import BlobStore
from mesh.runtime.trunk_home_map import home_map_binding
from mesh.wire import ids


def frame_for(nid: int, n_blocks: int, fill: int = 0) -> bytes:
    bs, k = 4096, 2048
    pkt = wire.Packet(sparse=True, k=k, values=np.full((n_blocks, k), fill, dtype=np.int8),
                      scales=np.ones(n_blocks, dtype=np.float32),
                      indices=np.tile(np.arange(0, bs, 2, dtype=np.uint16), (n_blocks, 1)))
    key = wire.ContributionKey(numel=n_blocks * bs, n_blocks=n_blocks, lane=wire.LANE_NORMAL, fresh=pkt, debt=None)
    return wire.encode_contribution(wire.Contribution(
        fragment_id=0, boundary_index=1, box_id=int(nid), geometry_hash=1, semantic_hash=2, topology_digest=0,
        ref_hash=5, summary=np.arange(8, dtype=np.float32), block_size=bs, value_bits=4, keys=[key], applied_seq=0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--seed-file", required=True)
    ap.add_argument("--blocks", type=int, default=400)
    args = ap.parse_args()
    seed = Path(args.seed_file).read_bytes()
    pub = OA.public_from_seed(seed)
    nid = TA.node_id_for_pubkey(pub)
    signer = TA.LearnerTrunkAuth(run_id=args.run_id, participant_id=ids.participant_id(pub), node_id=nid, seed=seed, pubkey=pub)
    frame = frame_for(nid, int(args.blocks))
    coded = cc.compact(frame, verify=False)
    env = {
        **home_map_binding(0, relays=[args.endpoint]), "run_epoch": 0, "term": 1, "fragment_id": 0, "version": 0,
        "base_digest": "0" * 32, "node_id": nid, "incarnation": 1, "offer_id": f"offer-{args.mode}",
        "c_tokens": 4096, "c_steps": 1,
        "lanes": [{"cls": "rda", "fresh_cid": BlobStore.cid_of(frame), "debt_cid": "", "fresh_bytes": len(frame),
                   "debt_bytes": 0, "g_norm": 1.0, "e_norm": 0.1}],
    }
    built, wire_pkts = [("rda", "fresh", frame)], [("rda", "fresh", coded)]
    if args.mode == "honest":
        md = signer.submit_metadata(env, built, wire_packets=wire_pkts)
    elif args.mode == "no_wire_sig":
        md = signer.submit_metadata(env, built)
    elif args.mode == "swapped_body":
        md = signer.submit_metadata(env, built, wire_packets=wire_pkts)
        wire_pkts = [("rda", "fresh", cc.compact(frame_for(nid, int(args.blocks) * 4, fill=1), verify=False))]
    else:
        raise SystemExit(f"unknown mode {args.mode}")
    with grpc.insecure_channel(args.endpoint) as ch:
        try:
            ack = pb_grpc.BackboneStub(ch).TrunkSubmitEnvelope(
                th.envelope_frames(args.run_id, env, wire_pkts), timeout=30.0, metadata=md)
            out = {"accepted": bool(ack.accepted), "reason": str(ack.reason or "")[:200]}
        except grpc.RpcError as exc:
            out = {"accepted": False, "reason": f"rpc:{exc.code().name}:{str(exc.details())[:160]}"}
    out.update(wire_bytes=len(wire_pkts[0][2]), built_bytes=len(frame))
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
