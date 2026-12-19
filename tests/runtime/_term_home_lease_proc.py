"""One trunk home taking its lease through its REAL relay transport (its own process, its own key).

argv: <relay addr> <run_object.cbor> <holder_id> <home seed file> <store endpoints> <unused> <fragments> [renew]
(the home is given no validator address: it finds the validators' signed address records in the store)
The transport is wired the way ``ops/a1/run_syncer_home.py`` wires it: the term hook of
``mesh.runtime.trunk_term_grant`` is attached when the tree has it (it does nothing unless the run
seals ``legacy_trunk_home.signed_terms``). Prints one JSON line: whether the home now leads, at
which term, and (when it leads) the proof it signs for the next record of each fragment at that
term, exactly as it would publish it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    from mesh.control import open_admission as OA
    from mesh.control.client import EtcdControlStore
    from mesh.runtime.backbone.trunk_auth import RECORD_SIG_HEADER, HomeTrunkAuth
    from mesh.runtime.backbone.trunk_transport import NotLeader, RelaySyncerTransport
    from mesh.wire import cbor

    addr, ro_path, holder, seed_file, endpoints = argv[0], argv[1], int(argv[2]), argv[3], argv[4]
    fragments = [int(x) for x in argv[6].split(",")]
    try:
        run_object = cbor.decode(Path(ro_path).read_bytes(), max_size=1 << 20)
        assert "legacy_trunk_home" in run_object
    except Exception:  # noqa: BLE001 - a run's signed envelope file, as a real home is started with
        from mesh.runtime import trunk_term_grant as _TG
        run_object = _TG._load_run_object(ro_path)
    from mesh.runtime.backbone.trunk_auth import load_ed25519_keypair
    seed, _pub = load_ed25519_keypair(seed_file)
    trunk_run = str(run_object["legacy_trunk_home"].get("run_id") or run_object["run_id"])
    auth = HomeTrunkAuth(run_id=trunk_run, holder_id=holder, seed=seed, pubkey=OA.public_from_seed(seed))
    keys = {int(h): bytes.fromhex(k) for h, k in run_object["legacy_trunk_home"]["home_pubkeys"].items()}
    transport = RelaySyncerTransport([addr], run_id=trunk_run, holder_id=holder, auth=auth,
                                     home_pubkeys=keys, timeout_s=20.0, max_attempts=1)
    try:
        from mesh.runtime import trunk_term_grant as TG
        attach = getattr(TG, "attach_to_home_transport", None)
    except ImportError:
        attach = None
    if attach is not None:
        attach(transport, run_object, store=EtcdControlStore([e for e in endpoints.split(",") if e], timeout=5.0),
               home_auth=auth)
    out: dict = {"holder_id": holder}
    try:
        grant = transport.lease(fragments)
        out.update(leads=True, term=int(grant))
        out["proofs"] = {}
        for f in fragments:
            rec = {"run_epoch": 0, "fragment_id": f, "version": 1, "prev_digest": "00" * 32,
                   "digest": f"{holder:064x}", "blob_cid": "", "kind": "update", "term": int(transport.term),
                   "holder_id": holder}
            ((name, value),) = auth.record_proof_metadata(rec)
            assert name == RECORD_SIG_HEADER
            out["proofs"][str(f)] = {"record": rec, "proof": json.loads(value)}
    except NotLeader as exc:
        out.update(leads=False, reason=str(exc.reason))
    print(json.dumps(out), flush=True)
    if len(argv) > 7 and argv[7]:
        # the same home, the same process, its renewal: one more line when a line arrives on stdin
        sys.stdin.readline()
        again: dict = {"holder_id": holder, "again": True}
        try:
            grant = transport.renew_lease() if out.get("leads") else transport.lease(fragments)
            again.update(leads=True, term=int(grant))
        except NotLeader as exc:
            again.update(leads=False, reason=str(exc.reason))
        print(json.dumps(again), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
