"""A compromised relay against the term authority: its own process, its own (relay) key, the
control store credentials every relay has, the validators' addresses, and whatever is public
(grants it has seen, claims it has captured). It holds no home key and no validator key.

argv: <run_object.cbor> <store endpoints> <validator urls> <fragment> <mode> [args]
Prints one JSON document describing what each step returned.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def _post(url: str, payload_cbor: bytes, claim_sig: bytes) -> dict:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/sign-term", method="POST", headers={"Content-Type": "application/json"},
        data=json.dumps({"payload_cbor_b64": base64.b64encode(payload_cbor).decode(),
                         "claim_sig_b64": base64.b64encode(claim_sig).decode()}).encode())
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return {"code": resp.status, "body": json.loads(resp.read(8192))}
    except urllib.error.HTTPError as exc:
        return {"code": exc.code, "body": json.loads(exc.read(8192) or b"{}")}


def main(argv: list[str]) -> int:
    from mesh.control import open_admission as OA
    from mesh.control.client import Delete, EtcdControlStore, Put
    from mesh.runtime import trunk_term_grant as TG
    from mesh.wire import cbor

    run_object = cbor.decode(Path(argv[0]).read_bytes(), max_size=1 << 20)
    store = EtcdControlStore([e for e in argv[1].split(",") if e], timeout=5.0)
    urls = [u for u in argv[2].split(",") if u]
    fragment = int(argv[3])
    mode = argv[4]
    key = TG.GRANT_KEY.format(run_id=run_object["run_id"], fragment=fragment)
    seed = os.urandom(32)                       # the relay's own key
    pub = OA.public_from_seed(seed)
    out: dict = {"mode": mode}
    if mode == "claim":
        # ask the validators for a term for a home of the relay's choosing
        victim_holder, term = int(argv[5]), int(argv[6])
        sealed = bytes.fromhex(run_object["legacy_trunk_home"]["home_pubkeys"][str(victim_holder)])
        tries = {
            # (a) the relay's own key as the home key of a sealed holder
            "own_key_as_home": TG.build_payload(run_object, fragment=fragment, term=term, holder_id=victim_holder, home_pubkey=pub),
            # (b) the holder's sealed key in the payload, the claim signed with the relay's key
            "sealed_key_relay_signature": TG.build_payload(run_object, fragment=fragment, term=term, holder_id=victim_holder, home_pubkey=sealed),
            # (c) a holder the run does not seal
            "unsealed_holder": TG.build_payload(run_object, fragment=fragment, term=term, holder_id=999, home_pubkey=pub),
        }
        for name, payload in tries.items():
            body = cbor.encode(payload)
            out[name] = [_post(u, body, TG.sign_claim(seed, body)) for u in urls]
    elif mode == "floors":
        # (third review, S5: the floors question is a POST signed by a sealed validator key; this
        # process holds none and signs with a key of its own)
        import urllib.request

        from nacl.signing import SigningKey

        from mesh.wire import cbor

        out["floors"] = []
        for u in urls:
            body = {"v": 1, "run_id": str(run_object["run_id"]), "what": "floors", "who": "val-9", "fragment": 0,
                    "nonce": os.urandom(16), "ts_ms": int(time.time() * 1000)}
            sk = SigningKey.generate()
            ask = {"body": body, "sig": bytes(sk.sign(b"mesh-trunk-term-ask-v1\0" + cbor.encode(body)).signature)}
            req = urllib.request.Request(f"{u.rstrip('/')}/v1/floors", method="POST", data=cbor.encode(ask))
            try:
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    out["floors"].append({"code": resp.status, "bytes": len(resp.read(1 << 20))})
            except urllib.error.HTTPError as exc:
                out["floors"].append({"code": exc.code})
    elif mode == "replay_claim":
        body, sig = bytes.fromhex(argv[5]), bytes.fromhex(argv[6])
        out["replay"] = [_post(u, body, sig) for u in urls]
    elif mode == "write_rows":
        # rows written with the relay's store credentials: an unsigned row, a row "signed" by the relay
        # under a validator's name, and (argv[5]) an older genuine grant put back
        holder, term = int(argv[6]), int(argv[7])
        payload = TG.build_payload(run_object, fragment=fragment, term=term, holder_id=holder,
                                   home_pubkey=bytes.fromhex(run_object["legacy_trunk_home"]["home_pubkeys"][str(holder)]))
        which = argv[5]
        if which == "unsigned":
            raw = cbor.encode({"payload": payload, "signatures": []})
        elif which == "self_signed":
            vid = sorted(v["validator_id"] for v in run_object["open_admission"]["validators"])
            signed = OA.sign_with_validators(TG.DOMAIN_GRANT, payload, {vid[0]: seed, vid[1]: seed})
            raw = cbor.encode(signed)
        elif which == "rollback":
            raw = bytes.fromhex(argv[8])
        elif which == "delete":
            raw = None
        else:
            raise SystemExit(f"unknown row kind {which}")
        res = store.txn([], [Delete(key)] if raw is None else [Put(key, raw)])
        out["written"] = bool(getattr(res, "succeeded", False))
        out["which"] = which
    else:
        raise SystemExit(f"unknown mode {mode}")
    out["at_ms"] = int(time.time() * 1000)
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
