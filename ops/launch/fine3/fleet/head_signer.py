#!/usr/bin/env python3
"""Operator CLI for ordering a NEW head signer during a running fleet (Item 3).

Runs where the dedicated operator key (``halt-resume-operator.seed``, NEVER root) and the
role-certificate issuer key (``operator.seed``) live. Collects validators' quorum signatures via
each live admission signer's ``/sign-head-signer`` HTTPS mTLS endpoint, submits the order to
``relays/0/pending-head-signer-order/<seq>``, and waits for the ``relays/registry`` leader to
commit it atomically.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def cmd_order(a) -> int:
    from mesh.control import head_signer_order as HSO, schema as S, validator_admission_service as VAS, validator_set as VS
    from mesh.control.client import Put
    from mesh.wire import cbor
    from ops.launch.fine3 import fleet_ops as FO, launch_common as LC

    work = Path(a.work).resolve()
    run_dir = work / "run"
    ro = FO._run_object(run_dir)
    if not HSO.gate(ro):
        raise SystemExit("REFUSED_POLICY: run does not seal relay_tier_policy.head_signer_replacement")
    binding = S.lineage_binding(**S.binding_of(ro))
    root_pub = Path(a.root_pub).resolve().read_bytes()[:32] if a.root_pub else (run_dir / "root.pub").read_bytes()[:32]
    op_cert = bytes(cbor.decode((run_dir / "relays.cbor").read_bytes())[0]["operator_cert"])
    role_issuer_seed = FO._seed_file(a.role_issuer_seed_file)
    dedicated_op_seed = FO._seed_file(a.operator_seed_file)
    add_pub = bytes.fromhex(str(a.add_pubkey_hex).strip())
    replace_peer = bytes.fromhex(str(a.replace_peer_hex).strip())

    LC._propagate_etcd_tls_env_from_work(work)
    ei = json.loads((work / "etcd_info.json").read_text(encoding="utf-8"))
    ns = argparse.Namespace(
        run_dir=run_dir,
        etcd_endpoints=str(a.etcd_endpoints),
        etcd_cluster_id=str(ei["cluster_id_hex"]),
        relay_validators="",
        relays="",
        tls_ca_cert=str(work / "pki" / "tls_ca.crt") if (work / "pki" / "tls_ca.crt").is_file() else None,
    )
    FO._tls_for_operator(ns)
    ro_live, store, _vals, _relays = FO._common(ns)
    try:
        rp = S.Partition(ro_live["run_id"], "relays")
        seq_row, _ = store.get(rp.key("head-signer-order/current-seq"))
        next_seq = (int(cbor.decode(seq_row.value)) + 1) if seq_row is not None else 1

        base = HSO.build_head_signer_order(
            run_object=ro_live,
            binding=binding,
            seq=next_seq,
            add_node_pubkey=add_pub,
            replace_peer_id=replace_peer,
            operator_cert=op_cert,
            role_issuer_seed=role_issuer_seed,
            serial_base=int(time.time()) * 10,
            valid_ms=None if not a.valid_s else int(float(a.valid_s) * 1000),
        )
        op_sig = HSO.sign_order_operator(base["order_body"], dedicated_op_seed)
        HSO.verify_order_operator_sig(base["order_body"], op_sig, run_object=ro_live, root_pubkey=root_pub)

        chain = VS.Chain(ro_live)
        try:
            chain.extend_many(VS.read_links(store, ro_live))
        except Exception:
            pass
        urls = [str(u).rstrip("/") for u in (a.validator_url or ()) if str(u).strip()]
        signer_tls = None
        if any(u.startswith("https://") for u in urls):
            adm = LC._admission_tls_from_work(work)
            cli = adm.get("coordinator_client") if isinstance(adm.get("coordinator_client"), dict) else {}
            signer_tls = VAS._SignerTLS.build(
                ca_path=str(adm["ca"]),
                cert_path=(cli.get("cert_path") or None),
                key_path=(cli.get("key_path") or None),
                run_object=ro_live,
            )
        val_sigs, errors = HSO.collect_quorum_head_signer_signatures(
            base["order_body"],
            op_sig,
            run_object=ro_live,
            validator_urls=urls,
            chain=chain,
            signer_tls=signer_tls,
            timeout_s=float(a.timeout_s),
        )
        if len(val_sigs) < int(chain.current.threshold):
            raise SystemExit(
                f"REFUSED_QUORUM: got {len(val_sigs)} validator signatures (need {chain.current.threshold}): {errors}"
            )
        payload = {**base, "operator_sig": op_sig, "validator_sigs": val_sigs}
        res_key = rp.key(f"head-signer-order-result/{next_seq}")
        old_res, _ = store.get(res_key)
        old_mod = int(old_res.mod_revision) if old_res is not None else 0
        if not store.txn([], [Put(rp.key(f"pending-head-signer-order/{next_seq}"), cbor.encode(payload))], []).succeeded:
            raise SystemExit("etcd txn failed submitting pending-head-signer-order")

        dl = time.monotonic() + float(a.commit_timeout_s)
        res = None
        while time.monotonic() < dl:
            cur, _ = store.get(res_key)
            if cur is not None and int(cur.mod_revision) > old_mod:
                res = cbor.decode(cur.value)
                break
            time.sleep(0.5)
        if not isinstance(res, dict) or not res.get("ok"):
            raise SystemExit(f"HEAD_SIGNER_ORDER_FAILED: {res}")
        committed, _ = store.get(rp.key(f"head-signer-order/{next_seq}"))
        if committed is None:
            raise SystemExit(f"HEAD_SIGNER_ORDER_MISSING: relays/0/head-signer-order/{next_seq} not found after commit")
        out = {
            "ok": True,
            "seq": next_seq,
            "add_peer_id": bytes(base["order_body"]["add_peer_id"]).hex(),
            "replace_peer_id": replace_peer.hex(),
            "signed_validators": sorted(val_sigs),
            "threshold": int(chain.current.threshold),
            "revision": res.get("revision"),
        }
        print("HEAD_SIGNER_ORDERED " + json.dumps(out, sort_keys=True), flush=True)
        return 0
    finally:
        try:
            store.close()
        except Exception:
            pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("order", help="order a new head signer (dedicated operator key + validators' quorum)")
    p.add_argument("--work", required=True)
    p.add_argument("--root-pub", default="")
    p.add_argument("--etcd-endpoints", required=True)
    p.add_argument("--add-pubkey-hex", required=True)
    p.add_argument("--replace-peer-hex", required=True)
    p.add_argument("--role-issuer-seed-file", required=True)
    p.add_argument("--operator-seed-file", required=True)
    p.add_argument("--validator-url", action="append", required=True)
    p.add_argument("--valid-s", type=float, default=0.0)
    p.add_argument("--timeout-s", type=float, default=15.0)
    p.add_argument("--commit-timeout-s", type=float, default=120.0)
    p.set_defaults(fn=cmd_order)
    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
