"""A separate attacker client for tests of the distribution tier's mirror: it has its OWN key (never a
sealed one) and tries to put bytes on a mirror and to replace its list. Prints one JSON line.

    python tests/runtime/_dist_attacker.py --mirror URL --run-id R [--replay-auth HEADER --replay-name NAME --replay-len N]
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nacl.signing import SigningKey  # noqa: E402

from mesh.runtime.trunk_syncer import dist  # noqa: E402


def _put(url: str, path: str, body: bytes, headers: dict) -> int:
    conn = http.client.HTTPConnection(urlsplit(url).netloc, timeout=10)
    try:
        conn.request("PUT", path, body=body, headers=headers)
        resp = conn.getresponse()
        resp.read()
        return int(resp.status)
    except OSError:
        return -1
    finally:
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--replay-auth", default="")
    ap.add_argument("--replay-name", default="")
    ap.add_argument("--replay-len", type=int, default=0)
    args = ap.parse_args()
    own = SigningKey.generate()
    junk = os.urandom(4096)
    name = dist.name_of_cid(dist.cid_of_bytes(junk))
    out = {
        # bytes under their true name, not signed at all
        "unsigned": _put(args.mirror, f"/b/{name}", junk, {}),
        # the same, signed with a key the run did not seal
        "own_key": _put(args.mirror, f"/b/{name}", junk, {
            dist.AUTH_HEADER: dist.put_auth(own, run_id=args.run_id, name=name, length=len(junk))}),
        # a mirror list signed with that key, naming the attacker's own address
        "own_list": _put(args.mirror, "/list", dist.sign_list(own, run_id=args.run_id, seq=2 ** 32 - 1,
                                                              mirrors=["http://203.0.113.9:1"], ttl_s=3600), {}),
    }
    if args.replay_auth:
        # a real push signature seen on the wire, replayed with other bytes of the same length under the same name
        out["replayed_auth_other_bytes"] = _put(args.mirror, f"/b/{args.replay_name}", os.urandom(int(args.replay_len)),
                                                {dist.AUTH_HEADER: args.replay_auth})
        # and for another name
        out["replayed_auth_other_name"] = _put(args.mirror, f"/b/{name}", junk, {dist.AUTH_HEADER: args.replay_auth})
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
