#!/usr/bin/env python3
"""Make the operator key pair that alone resumes a halted trunk fragment.

Writes ``halt-resume-operator.seed`` (32 bytes, mode 0600) and ``halt-resume-operator.pub`` (the public key
as 64 hex characters) into ``--out`` and prints the public key only. The public key is handed to
``launch_common.py finalize --trunk-halt-resume-pubkey <the .pub file>``, which seals it as
``legacy_trunk_home.halt_resume_pubkey``; the seed is what ``resume_halted_fragment.py --seed-file`` reads.
MOVE THE SEED OFF THE CONTROL HOST once the run is sealed: whoever holds it can reopen a halted fragment.
A pair that is already there is kept (the command can be run again); nothing is derived from any other
key of the run.

usage: make_halt_resume_operator_key.py --out DIR
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SEED_FILE = "halt-resume-operator.seed"
PUB_FILE = "halt-resume-operator.pub"


def make(out: Path) -> tuple[str, bool]:
    """(public key hex, whether a new pair was written)."""
    from nacl.signing import SigningKey

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seed_p, pub_p = out / SEED_FILE, out / PUB_FILE
    if seed_p.exists():
        seed = seed_p.read_bytes()
        if len(seed) != 32:
            raise SystemExit(f"REFUSED_HALT_RESUME_KEY: {seed_p} is not a 32 byte seed")
        pub = bytes(SigningKey(seed).verify_key).hex()
        if not pub_p.exists() or pub_p.read_text(encoding="utf-8").strip() != pub:
            pub_p.write_text(pub + "\n", encoding="utf-8")
        return pub, False
    seed = os.urandom(32)
    fd = os.open(str(seed_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, seed)
    finally:
        os.close(fd)
    pub = bytes(SigningKey(seed).verify_key).hex()
    pub_p.write_text(pub + "\n", encoding="utf-8")
    return pub, True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    pub, new = make(Path(a.out))
    print(f"HALT_RESUME_OPERATOR_KEY_{'WRITTEN' if new else 'KEPT'} pub={pub} seed_file={Path(a.out) / SEED_FILE} "
          "(move the seed off the control host)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
