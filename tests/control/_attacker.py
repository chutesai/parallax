"""A separate attacker process for the blackout re-entry tests. It holds ONLY what its role holds:

``relay``      the control store's address (every relay has it) and a key of its own that is no validator's;
``validator``  the store's address and ONE validator's seed file.

usage: _attacker.py <role> <store url> <run object cbor file> <key file> [validator id]

It reads the committed head and writes, into the store, the most useful rows it can make for it: a re-entry
proposal for the committed head (and one for the head before it), its signature under every validator name,
and an "operator" record signed with its key. It prints what it wrote. It imports the product's encoders so
that its rows are well formed; it calls nothing that signs with a key it was not given.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from mesh.control import blackout_quorum as BQ
from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.client import EtcdControlStore, Put
from mesh.wire import cbor


def main() -> int:
    role, url, ro_path, key_path = sys.argv[1:5]
    ro = cbor.decode(Path(ro_path).read_bytes())
    seed = Path(key_path).read_bytes()
    store = EtcdControlStore([url], timeout=5.0)
    sp = S.Partition(ro["run_id"], "services")
    durable = BQ.read_durable_head(store, sp)
    now = int(sys.argv[6]) if len(sys.argv) > 6 else durable["head"]["time_unix_ms"] + 300_000
    payload = BQ.build_payload(authority="validators", binding=S.binding_of(ro), etcd_cluster_id=BQ.cluster_id_hex(store),
                               durable=durable, issued_unix_ms=now)
    sig = OA.sign_partial(BQ.DOMAIN_QUORUM, payload, validator_seed=seed)
    names = [v["validator_id"] for v in ro["validator_quorum"]["validators"]]
    rows = [Put(sp.key(BQ.PROPOSAL_KEY), cbor.encode(payload))]
    if role == "validator":
        rows.append(Put(sp.key(BQ.SIG_PREFIX + sys.argv[5]), BQ._sig_row(payload, sig)))
        rows += [Put(sp.key(BQ.SIG_PREFIX + n), BQ._sig_row(payload, sig)) for n in names if n != sys.argv[5]]
    else:
        rows += [Put(sp.key(BQ.SIG_PREFIX + n), BQ._sig_row(payload, sig)) for n in names]
    operator = dict(payload, authority="operator")
    rows.append(Put(sp.key(BQ.OPERATOR_KEY), cbor.encode({"payload": operator, "operator": {
        "pubkey": OA.public_from_seed(seed), "sig": OA.sign_bytes(seed, BQ.DOMAIN_OPERATOR + cbor.encode(operator))}})))
    ok = store.txn([], rows).succeeded
    store.close()
    print(json.dumps({"role": role, "wrote_rows": len(rows), "committed": bool(ok), "head_seq": durable["seq"]}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
