#!/usr/bin/env python3
"""Run ON A RELAY HOST, with the relay stopped: give the relay a live peer record signed by its own node key.

The ceremony signs each relay's first peer record and a peer record lives ten minutes; a running relay renews
its own. A relay that is started when the record of its volume has expired (first start long after the
ceremony; a start after a long stop) is refused. This step issues the next record of the volume's own
sequence, on the relay's host, with the relay's own key, and places it in the control store where the other
relays read it (``mesh/control/relay_first_record.py`` has the rules and the refusals). It needs no other
key. The relay unit runs it before every start (``ExecStartPre``); a record that is alive is left alone.

    relay_record.py --work-dir WORK --relay-index N                 the kit's layout (cluster_info.json)
    relay_record.py --run-dir RUN --volume VOLUME --etcd URL[,URL]  explicit paths
        [--tls-ca F --tls-cert F --tls-key F]

Prints one line: RELAY_RECORD_ISSUED, RELAY_RECORD_ALIVE or RELAY_RECORD_REFUSED. Exit 0, 0, 1.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _from_work(work: Path, index: int) -> dict:
    info = json.loads((work / "cluster_info.json").read_text(encoding="utf-8"))
    ei = work / "etcd_info.json"
    eps = json.loads(ei.read_text(encoding="utf-8"))["endpoints"] if ei.is_file() else list(info["etcd_endpoints"])
    out = {"run_dir": Path(info["run_dir"]), "volume": work / "volumes" / f"relay-{index}", "etcd": list(eps)}
    pki = info.get("tls_pki") if isinstance(info.get("tls_pki"), dict) else None
    rc = ((pki or {}).get("relays") or {}).get(str(index))
    if pki and isinstance(rc, dict):
        # the certificate the relay itself is given for the control store
        out.update(tls_ca=str(pki["ca_cert_path"]), tls_cert=str(rc["cert_path"]), tls_key=str(rc["key_path"]))
    return out


def run(*, run_dir: Path, volume: Path, etcd: list[str], tls_ca: str | None = None, tls_cert: str | None = None,
        tls_key: str | None = None, out=print) -> int:
    from mesh.control import relay_first_record as RFR
    from mesh.control.client import EtcdControlStore
    from mesh.wire.status import DynError

    ctx = None
    if tls_ca:
        from mesh.runtime.backbone.tls import make_etcd_ssl_context

        ctx = make_etcd_ssl_context(ca_path=tls_ca, cert_path=tls_cert or "", key_path=tls_key or "")
    store = EtcdControlStore(list(etcd), ssl_context=ctx)
    try:
        try:
            got = RFR.issue(run_dir=run_dir, volume=volume, store=store)
        except DynError as exc:
            out(f"RELAY_RECORD_REFUSED volume={volume} {exc.status.name}: {exc}")
            return 1
        except Exception as exc:  # noqa: BLE001 - the unit retries; the line says why
            out(f"RELAY_RECORD_REFUSED volume={volume} {type(exc).__name__}: {exc}")
            return 1
    finally:
        store.close()
    left = (got["expiry_unix_ms"] - time.time_ns() // 1_000_000) // 1000
    out(f"RELAY_RECORD_{'ISSUED' if got['issued'] else 'ALIVE'} peer={got['peer_id'][:16]} seq={got['seq']} "
        f"valid_for_s={left} signed_by=the relay's own node key ({got['why']})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir")
    ap.add_argument("--relay-index", type=int)
    ap.add_argument("--run-dir")
    ap.add_argument("--volume")
    ap.add_argument("--etcd", help="control store client URLs, comma separated")
    ap.add_argument("--tls-ca")
    ap.add_argument("--tls-cert")
    ap.add_argument("--tls-key")
    a = ap.parse_args(argv)
    if a.work_dir:
        if a.relay_index is None:
            ap.error("--work-dir needs --relay-index")
        kw = _from_work(Path(a.work_dir).resolve(), a.relay_index)
    else:
        if not (a.run_dir and a.volume and a.etcd):
            ap.error("give --work-dir and --relay-index, or --run-dir, --volume and --etcd")
        kw = {"run_dir": Path(a.run_dir), "volume": Path(a.volume), "etcd": [e for e in a.etcd.split(",") if e],
              "tls_ca": a.tls_ca, "tls_cert": a.tls_cert, "tls_key": a.tls_key}
    return run(**kw, out=lambda s: print(s, flush=True))


if __name__ == "__main__":
    sys.exit(main())
