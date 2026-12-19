"""One trunk home claiming lease terms from the term authority (its own process, its own key).

argv: <run_object.cbor> <store endpoints> <holder_id> <home seed file> <validator urls> <fragments> <rounds> <start_at>
Prints one JSON line per claim: {"fragment", "round", "term", "holder_id", "raw"} or {"fragment", "round", "error"}.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def main(argv: list[str]) -> int:
    from mesh.control.client import EtcdControlStore
    from mesh.runtime import trunk_term_grant as TG
    from mesh.wire import cbor

    run_object = cbor.decode(Path(argv[0]).read_bytes(), max_size=1 << 20)
    store = EtcdControlStore([e for e in argv[1].split(",") if e], timeout=5.0)
    holder = int(argv[2])
    seed = Path(argv[3]).read_bytes()
    # each listener is asked as the validator whose signed address record names it (third review, S5:
    # a validator's answers are signed and verified against that validator's sealed key)
    # An item ``<validator id>=<url>`` says outright which validator the home believes it is talking to
    # (a party in between answers at another address than the validator's own record names).
    who = {url: vid for vid, (url, _ts) in TG.read_signer_urls(store, run_object).items()}
    ask = []
    for item in (x for x in argv[4].split(",") if x):
        vid, sep, url = item.partition("=")
        if not sep or not url.startswith("http"):
            vid, url = who.get(item, ""), item
        try:
            ask.append(TG.http_ask(url, run_object=run_object, validator_id=vid, holder_id=holder, home_seed=seed))
        except TypeError:           # a tree from before the third review: answers were not signed, nobody was named
            ask.append(TG.http_ask(url))
    fragments = [int(x) for x in argv[5].split(",")]
    rounds = int(argv[6])
    start_at = float(argv[7])
    time.sleep(max(0.0, start_at - time.time()))
    for rnd in range(rounds):
        for f in fragments:
            try:
                grant, raw = TG.claim(store, run_object, fragment=f, holder_id=holder, home_seed=seed, ask=ask)
                print(json.dumps({"fragment": f, "round": rnd, "term": grant["term"], "holder_id": grant["holder_id"],
                                  "raw": raw.hex()}), flush=True)
            except Exception as exc:  # noqa: BLE001 - reported, judged by the test
                print(json.dumps({"fragment": f, "round": rnd, "error": f"{type(exc).__name__}: {exc}"[:300]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
