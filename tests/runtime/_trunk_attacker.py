"""A separate attacker process for the relay trunk upload tests.

It holds no key.  For each call it sends the first frame of a well-formed
stream (the header, with no signed metadata), holds the rest of the body back
for ``--pause-s`` seconds, then sends it.  A relay that checks the caller
before it reads the body answers during the pause and takes no slot of its
large-payload gate meanwhile.  One JSON line per call: the relay's answer and
how long it took.

``--streams N`` opens N calls of the same kind at once.
``--mode submit_compact`` uploads one offer whose only frame is in the compact
coding and expands to ``--expand-mib`` MiB, with no signature.

``--mode submit_compact_signed`` is the same upload from a caller that HOLDS a key
(``--seed-hex``, else a fresh one nobody admitted) and signs everything a learner
signs with the real learner signer; it sends no session proof.  The remaining
modes send a first frame a relay cannot read a caller from (an empty envelope,
an empty checkpoint, a mirror phase with a made-up proof header, an unknown
phase, an empty record) and hold the body back.

``--mode read_absolute_stalled`` / ``read_checkpoint_stalled`` opens a read of the stored
absolute (the stored checkpoint) with no key, takes its
first frame and then reads nothing for ``--pause-s`` seconds (a reader that never
drains).  ``--mode chain_offer`` / ``chain_put_blob`` send the header of an upload on
the canonical-root chain lane (it has no caller authentication) and hold the body back.

``--mode contribute`` / ``contribute_no_header`` send the header of a contribution on the
collective lane (no caller authentication) and hold the body back, or a body with no
header at all.  ``--mode bundle_generic`` / ``bundle_handoff_no_auth`` /
``bundle_handoff_own_key`` send the first chunk of a bundle (a channel with no writer
statement; a handoff channel without one; a handoff channel with a statement signed by
a key the attacker made up) and hold the body back.

It imports the client-side frame builders only and shares no memory with the relay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from types import SimpleNamespace

import grpc
import numpy as np

from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.store import BlobStore
from mesh.runtime.trunk_home_map import home_map_binding


def big_canonical_frame(n_blocks: int) -> bytes:
    """A standard offer frame that is almost all positions: one key, every
    block with 2048 of 4096 positions (0, 2, 4, ...), values zero."""
    from mesh.runtime.backbone import csrda_wire as wire

    bs, k = 4096, 2048
    vals = np.zeros((n_blocks, k), dtype=np.int8)
    scales = np.ones(n_blocks, dtype=np.float32)
    idx = np.tile(np.arange(0, bs, 2, dtype=np.uint16), (n_blocks, 1))
    pkt = wire.Packet(sparse=True, k=k, values=vals, scales=scales, indices=idx)
    key = wire.ContributionKey(numel=n_blocks * bs, n_blocks=n_blocks, lane=wire.LANE_NORMAL, fresh=pkt, debt=None)
    return wire.encode_contribution(wire.Contribution(
        fragment_id=0, boundary_index=0, box_id=0, geometry_hash=1, semantic_hash=2, topology_digest=0, ref_hash=5,
        summary=np.arange(8, dtype=np.float32), block_size=bs, value_bits=4, keys=[key], applied_seq=1))


def _held(frames, pause_s: float):
    frames = list(frames)
    yield frames[0]
    time.sleep(pause_s)
    yield from frames[1:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--pause-s", type=float, default=0.0)
    ap.add_argument("--body-bytes", type=int, default=3 << 20)
    ap.add_argument("--expand-mib", type=int, default=16)
    ap.add_argument("--seed-hex", default="")
    ap.add_argument("--no-head-statement", action="store_true")
    ap.add_argument("--claim-pub-hex", default="")
    ap.add_argument("--resume-after-pause", action="store_true")
    ap.add_argument("--save-header", default="")
    ap.add_argument("--header-file", default="")
    # third review, S9
    ap.add_argument("--mutate", default="", help="submit_replay: rewrite the JSON text of the observed signed header "
                    "(space, spaces, reorder, extra:<n>, upper) without changing what it says")
    ap.add_argument("--relay-seed-file", default="", help="add the per-call relay statement of this relay key")
    ap.add_argument("--audience-hex", default="")
    ap.add_argument("--offer-tag", default="")
    args = ap.parse_args()
    relays = [args.endpoint]
    body = b"\x5a" * int(args.body_bytes)
    results: list[dict] = []
    lock = threading.Lock()

    def one(i: int) -> None:
        t0 = time.monotonic()
        with grpc.insecure_channel(args.endpoint, options=[("grpc.max_send_message_length", 64 << 20),
                                                            ("grpc.max_receive_message_length", 64 << 20)]) as ch:
            stub = pb_grpc.BackboneStub(ch)
            try:
                if args.mode == "put_absolute":
                    frames = th.absolute_put_frames(
                        args.run_id, 0, 5 + i, hashlib.blake2b(body, digest_size=16).hexdigest(), body, term=1,
                        replicate=True, holder_id=0, chunk=1 << 20)
                    ack = stub.TrunkPutAbsolute(_held(frames, args.pause_s), timeout=60.0)
                elif args.mode == "put_checkpoint":
                    payloads = {"pub": body, "u": b"u" * 64, "controller": b'{"step":1}'}
                    ckpt = {
                        **home_map_binding(0, relays=relays), "run_epoch": 0, "term": 1, "fragment_id": 0,
                        "version": 5 + i, "digest": hashlib.blake2b(body, digest_size=16).hexdigest(),
                        "pub_cid": BlobStore.cid_of(body), "u_cid": BlobStore.cid_of(payloads["u"]), "r_cid": "",
                        "controller_cid": BlobStore.cid_of(payloads["controller"]), "env_digest": "e" * 32,
                        "ingest_seq": 0,
                    }
                    frames = th.checkpoint_frames(args.run_id, ckpt, payloads, replicate=True, holder_id=0, chunk=1 << 20)
                    ack = stub.TrunkPutCheckpoint(_held(frames, args.pause_s), timeout=60.0)
                elif args.mode == "publish_blob":
                    frames = th.publish_frames(
                        args.run_id, None, body, phase="blob", fragment_id=0, version=5 + i,
                        blob_cid=BlobStore.cid_of(body), term=1, holder_id=0, chunk=1 << 20)
                    ack = stub.TrunkPublishVersion(_held(frames, args.pause_s), timeout=60.0)
                elif args.mode == "submit_compact":
                    from mesh.runtime.backbone import csrc_compact as cc

                    frame = big_canonical_frame(max(1, (int(args.expand_mib) << 20) // 5200))
                    coded = cc.compact(frame, verify=False)
                    assert coded is not None and len(coded) < len(frame) // 50
                    env = {
                        **home_map_binding(0, relays=relays), "run_epoch": 0, "term": 1, "fragment_id": 0,
                        "version": 0, "base_digest": "0" * 32, "node_id": 7, "incarnation": 1,
                        "offer_id": f"atk-{i}", "c_tokens": 4096, "c_steps": 1,
                        "lanes": [{"cls": "rda", "fresh_cid": BlobStore.cid_of(frame), "debt_cid": "",
                                   "fresh_bytes": len(frame), "debt_bytes": 0, "g_norm": 1.0, "e_norm": 0.1}],
                    }
                    frames = th.envelope_frames(args.run_id, env, [("rda", "fresh", coded)])
                    ack = stub.TrunkSubmitEnvelope(_held(frames, args.pause_s), timeout=60.0)
                    with lock:
                        results.append({"wire_bytes": len(coded), "expanded_bytes": len(frame)})
                elif args.mode == "submit_compact_signed":
                    import os

                    from mesh.runtime.backbone import csrc_compact as cc
                    from mesh.runtime.backbone import trunk_auth as ta
                    from mesh.wire import envelope as wenv, ids

                    seed = bytes.fromhex(args.seed_hex) if args.seed_hex else os.urandom(32)
                    pub = wenv.pubkey_of_seed(seed)
                    nid = ta.node_id_for_pubkey(pub)
                    # --claim-pub-hex: name ANOTHER (admitted) learner's public key and ids, sign with our own
                    claim_pub = bytes.fromhex(args.claim_pub_hex) if args.claim_pub_hex else pub
                    signer_nid, nid = nid, ta.node_id_for_pubkey(claim_pub)
                    frame = big_canonical_frame(max(1, (int(args.expand_mib) << 20) // 5200))
                    coded = cc.compact(frame, verify=False)
                    assert coded is not None and len(coded) < len(frame) // 50
                    env = {
                        **home_map_binding(0, relays=relays), "run_epoch": 0, "term": 1, "fragment_id": 0,
                        "version": 0, "base_digest": "0" * 32, "node_id": nid, "incarnation": 1,
                        "offer_id": f"signed-{i}-{seed.hex()[:8]}{args.offer_tag}", "c_tokens": 4096, "c_steps": 1,
                        "lanes": [{"cls": "rda", "fresh_cid": BlobStore.cid_of(frame), "debt_cid": "",
                                   "fresh_bytes": len(frame), "debt_bytes": 0, "g_norm": 1.0, "e_norm": 0.1}],
                    }
                    signer = ta.LearnerTrunkAuth(run_id=args.run_id, participant_id=ids.participant_id(pub),
                                                 node_id=signer_nid, seed=seed, pubkey=pub)
                    md = signer.submit_metadata(env, [("rda", "fresh", frame)], wire_packets=[("rda", "fresh", coded)])
                    if args.claim_pub_hex:
                        md = [(k, json.dumps(dict(json.loads(v), pubkey_hex=claim_pub.hex(), node_id=nid,
                                                  participant_id=ids.participant_id(claim_pub)),
                                             sort_keys=True, separators=(",", ":")) if k == ta.NODE_AUTH_HEADER else v)
                              for k, v in md]
                    if args.no_head_statement:
                        md = [(k, json.dumps({a: b for a, b in json.loads(v).items() if not a.startswith("wire_")},
                                             sort_keys=True, separators=(",", ":")) if k == ta.NODE_AUTH_HEADER else v)
                              for k, v in md]
                    if args.save_header:
                        # what an observer of the wire sees of this upload: its envelope and signed headers
                        with open(args.save_header, "w", encoding="utf-8") as fh:
                            json.dump({"env": env, "md": [list(x) for x in md]}, fh)
                    frames = th.envelope_frames(args.run_id, env, [("rda", "fresh", coded)], chunk=8 << 10)
                    if args.relay_seed_file:
                        # the leg a relay makes when it hands a learner's upload on: the learner's
                        # headers unchanged, plus the relay's own statement for this call
                        from pathlib import Path as _P

                        from mesh.runtime.backbone import relay_caller_auth as RCA

                        frames = list(frames)
                        md = list(md) + [(RCA.METADATA_KEY, RCA.sign_call(
                            _P(args.relay_seed_file).read_bytes(), run_id=args.run_id, method="TrunkSubmitEnvelope",
                            audience=bytes.fromhex(args.audience_hex), digest=RCA.request_digest(frames[0])))]
                    ack = stub.TrunkSubmitEnvelope(_held(frames, args.pause_s), timeout=60.0, metadata=md)
                    with lock:
                        results.append({"wire_bytes": len(coded), "expanded_bytes": len(frame)})
                elif args.mode == "submit_empty_envelope":
                    from mesh.runtime.backbone import backbone_pb2 as pb

                    header = pb.TrunkEnvelopeHeader(
                        run_id=args.run_id, envelope_json="{}",
                        packets=[pb.TrunkPacketMeta(cls="rda", kind="fresh", cid=BlobStore.cid_of(body), nbytes=len(body))])
                    frames = [pb.TrunkEnvelopeFrame(header=header, packet_index=-1)] + [
                        pb.TrunkEnvelopeFrame(packet_index=0, payload=body[o:o + (64 << 10)],
                                              last=(o + (64 << 10) >= len(body)))
                        for o in range(0, len(body), 64 << 10)]
                    ack = stub.TrunkSubmitEnvelope(_held(frames, args.pause_s), timeout=60.0)
                elif args.mode == "put_checkpoint_empty_json":
                    from mesh.runtime.backbone import backbone_pb2 as pb

                    header = pb.TrunkCheckpointHeader(
                        run_id=args.run_id, checkpoint_json="{}", replicate=True, holder_id=0,
                        payloads=[pb.TrunkPayloadMeta(name="pub", cid=BlobStore.cid_of(body), nbytes=len(body))])
                    frames = [pb.TrunkCheckpointFrame(header=header, payload_index=-1, found=True)] + [
                        pb.TrunkCheckpointFrame(payload_index=0, payload=body[o:o + (1 << 20)],
                                                last=(o + (1 << 20) >= len(body)), found=True)
                        for o in range(0, len(body), 1 << 20)]
                    ack = stub.TrunkPutCheckpoint(_held(frames, args.pause_s), timeout=60.0)
                elif args.mode in ("publish_mirror_dummy", "publish_bogus_phase", "publish_empty_record"):
                    from mesh.runtime.backbone import backbone_pb2 as pb

                    phase = {"publish_mirror_dummy": "mirror", "publish_bogus_phase": "bogus",
                             "publish_empty_record": "record"}[args.mode]
                    header = pb.TrunkPublishHeader(
                        run_id=args.run_id, record_json="{}", record_hash=th.blake(b"{}"), total_bytes=len(body),
                        phase=phase, fragment_id=0, version=5 + i, blob_cid=BlobStore.cid_of(body), term=1, holder_id=0)
                    frames = [pb.TrunkPublishFrame(header=header, payload=body[:64 << 10])] + [
                        pb.TrunkPublishFrame(payload=body[o:o + (64 << 10)]) for o in range(64 << 10, len(body), 64 << 10)]
                    md = [("x-mesh-trunk-record-sig", "dummy")] if phase == "mirror" else None
                    ack = stub.TrunkPublishVersion(_held(frames, args.pause_s), timeout=60.0, metadata=md)
                elif args.mode in ("read_absolute_stalled", "read_checkpoint_stalled"):
                    from mesh.runtime.backbone import backbone_pb2 as pb

                    if args.mode == "read_absolute_stalled":
                        call = stub.TrunkFetchAbsolute(
                            pb.TrunkAbsoluteRequest(run_id=args.run_id, fragment_id=0, version=-1), timeout=60.0)
                    else:
                        call = stub.TrunkGetCheckpoint(
                            pb.TrunkCheckpointRequest(run_id=args.run_id, fragment_id=0, version=-1,
                                                      metadata_only=False), timeout=60.0)
                    try:
                        first = next(call)
                        got = len(first.payload)
                        time.sleep(args.pause_s)
                        if args.resume_after_pause:
                            # a reader that is only slow: it goes on reading after its pause
                            for frame in call:
                                got += len(frame.payload)
                            ack = SimpleNamespace(accepted=True, reason=f"read {got} bytes after the pause")
                        else:
                            call.cancel()
                            ack = SimpleNamespace(accepted=True, reason=f"first frame {got} bytes, then stalled")
                    except grpc.RpcError as exc:
                        ack = SimpleNamespace(accepted=False, reason=f"rpc:{exc.code().name}:{str(exc.details())[:120]}")
                elif args.mode in ("chain_offer", "chain_put_blob"):
                    from mesh.runtime.backbone import backbone_pb2 as pb

                    if args.mode == "chain_offer":
                        frames = [pb.TrunkOfferFrame(header=pb.TrunkOfferHeader(
                            run_id=args.run_id, binding_json="{}", total_bytes=len(body)))] + [
                            pb.TrunkOfferFrame(payload=body[o:o + (64 << 10)]) for o in range(0, len(body), 64 << 10)]
                        rep = stub.TrunkOffer(_held(frames, args.pause_s), timeout=60.0)
                        ack = SimpleNamespace(accepted=bool(rep.admitted), reason=str(rep.reason))
                    else:
                        frames = [pb.TrunkBlobFrame(header=pb.TrunkBlobHeader(
                            run_id=args.run_id, kind="snapshot", label="x", total_bytes=len(body)))] + [
                            pb.TrunkBlobFrame(payload=body[o:o + (64 << 10)]) for o in range(0, len(body), 64 << 10)]
                        ack = stub.TrunkPutBlob(_held(frames, args.pause_s), timeout=60.0)
                elif args.mode in ("contribute", "contribute_no_header"):
                    from mesh.runtime.backbone import backbone_pb2 as pb

                    frames = [pb.Frame(payload=body[o:o + (64 << 10)]) for o in range(0, len(body), 64 << 10)]
                    if args.mode == "contribute":
                        frames.insert(0, pb.Frame(header=pb.Header(
                            run_id=args.run_id, composer_id=7, node_id=7, merge="mean", dtype="f32",
                            total_bytes=len(body), idempotency_key=f"atk-{i}")))
                    rep = stub.Contribute(_held(frames, args.pause_s), timeout=60.0)
                    ack = SimpleNamespace(accepted=not rep.error, reason=str(rep.error))
                elif args.mode in ("bundle_generic", "bundle_handoff_no_auth", "bundle_handoff_own_key"):
                    import os

                    from mesh.runtime.backbone import backbone_pb2 as pb

                    channel = "scale-launch-block0" if args.mode == "bundle_generic" else "ownership-handoff/1/0"
                    header = pb.BundleHeader(
                        run_id=args.run_id, channel=channel, composer_id=0, node_id=0, term=1, version=1,
                        checksum=hashlib.blake2b(body, digest_size=16).hexdigest())
                    step = 64 << 10
                    frames = [pb.BundleChunk(header=header, total_bytes=len(body), payload=body[:step],
                                             last_chunk=len(body) <= step)] + [
                        pb.BundleChunk(payload=body[o:o + step], last_chunk=o + step >= len(body))
                        for o in range(step, len(body), step)]
                    md = None
                    if args.mode == "bundle_handoff_own_key":
                        from mesh.control import ownership_epoch as OE
                        from mesh.wire import envelope as wenv, ids

                        seed = os.urandom(32)
                        md = [(OE.WRITER_AUTH_METADATA_KEY, OE.sign_writer_publish_auth(
                            node_seed=seed, run_id=args.run_id, participant_id=ids.participant_id(wenv.pubkey_of_seed(seed)),
                            incarnation=1, composer_id=0, epoch=1, payload=body, channel=channel))]
                    rep = stub.PublishBundle(_held(frames, args.pause_s), timeout=60.0, metadata=md)
                    ack = SimpleNamespace(accepted=bool(rep.accepted), reason=str(rep.reason))
                elif args.mode == "submit_replay":
                    # an observed envelope and its signed headers, presented again with a body of ours
                    with open(args.header_file, encoding="utf-8") as fh:
                        seen = json.load(fh)
                    frames = th.envelope_frames(args.run_id, seen["env"], [("rda", "fresh", body)], chunk=64 << 10)
                    md = [tuple(x) for x in seen["md"]]
                    if args.mutate:
                        from mesh.runtime.backbone import trunk_auth as ta

                        def rewrite(text: str) -> str:
                            obj = json.loads(text)
                            if args.mutate == "space":
                                return text + " "
                            if args.mutate == "spaces":
                                return json.dumps(obj, sort_keys=True, separators=(", ", ": "))
                            if args.mutate == "reorder":
                                return json.dumps(dict(reversed(list(obj.items()))), separators=(",", ":"))
                            if args.mutate.startswith("extra:"):
                                return json.dumps(dict(obj, x=int(args.mutate.split(":", 1)[1]) + i),
                                                  sort_keys=True, separators=(",", ":"))
                            if args.mutate == "upper":
                                return json.dumps(dict(obj, wire_sig_hex=str(obj["wire_sig_hex"]).upper(),
                                                       sig_hex=str(obj["sig_hex"]).upper(),
                                                       pubkey_hex=str(obj["pubkey_hex"]).upper()),
                                                  sort_keys=True, separators=(",", ":"))
                            raise SystemExit(f"unknown --mutate {args.mutate}")

                        md = [(k, rewrite(v) if k == ta.NODE_AUTH_HEADER else v) for k, v in md]
                    ack = stub.TrunkSubmitEnvelope(_held(frames, args.pause_s), timeout=60.0, metadata=md)
                else:
                    raise SystemExit(f"unknown mode {args.mode}")
                out = {"accepted": bool(ack.accepted), "reason": str(ack.reason or "")[:200]}
            except grpc.RpcError as exc:
                out = {"accepted": False, "reason": f"rpc:{exc.code().name}:{str(exc.details())[:160]}"}
        out["elapsed_s"] = round(time.monotonic() - t0, 3)
        with lock:
            results.append(out)

    threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(int(args.streams))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=90.0)
    print(json.dumps({"calls": [r for r in results if "accepted" in r],
                      "sizes": [r for r in results if "wire_bytes" in r]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
