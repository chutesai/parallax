"""One validator's term signer as its own process (it alone ever holds its seed).

``keygen <dir>``: make a seed in ``<dir>/seed`` (mode 0600) and print the public key (hex).
``floor <dir> <run_object.cbor> <term>``: the operator's floor file for that validator (0 at genesis).
``serve <dir> <validator_id> <run_object.cbor> <store endpoints>``: sign term claims at a loopback
listener (printed as ``URL <url>``) until stdin closes. The record of what was signed is
``<dir>/terms.json``; a restart of this process with the same directory keeps it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    from mesh.control import open_admission as OA

    d = Path(argv[1])
    if argv[0] == "keygen":
        d.mkdir(parents=True, exist_ok=True)
        seed = os.urandom(32)
        fd = os.open(str(d / "seed"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(seed)
        print(OA.public_from_seed(seed).hex(), flush=True)
        return 0
    from mesh.control.client import EtcdControlStore
    from mesh.runtime import trunk_term_grant as TG
    from mesh.wire import cbor

    if argv[0] == "floor":
        # the operator's step: ``floor <dir> <run_object.cbor> <term>``
        ro = cbor.decode(Path(argv[2]).read_bytes(), max_size=1 << 20)
        write = getattr(TG, "write_operator_floor", None)
        if write is not None:
            write(str(d / "terms.json"), ro, int(argv[3]))
        return 0
    run_object = cbor.decode(Path(argv[3]).read_bytes(), max_size=1 << 20)
    store = EtcdControlStore([e for e in argv[4].split(",") if e], timeout=5.0) if argv[4] != "-" else None
    signer = TG.TermSigner(run_object, validator_id=argv[2], validator_seed=(d / "seed").read_bytes(),
                           state_path=str(d / "terms.json"), store=store)
    _srv, url = TG.start_term_signer_http(signer)
    if store is not None:
        signer.announce(url)
    print(f"URL {url}", flush=True)
    sys.stdin.read()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
