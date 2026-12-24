"""Child process of test_h7_zstd_single_frame.py: runs the REAL canon_zstd and zblob modules on one
zstd binding and prints one JSON object. It loads the two modules by path (they need only the standard
library), so it also runs under an interpreter that has no numpy (the one with ``compression.zstd``).

    probe.py <repo root> <binding> [<extra sys.path entry>]   reads a JSON request on stdin

Request: {"seed": int, "fuzz": int, "foreign": {name: hex container}}
"""
from __future__ import annotations

import importlib.util
import json
import random
import struct
import sys
import tracemalloc
import types
from pathlib import Path

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
EMPTY_FRAME = ZSTD_MAGIC + b"\x20\x00\x01\x00\x00"                 # single segment, content size 0, one empty raw block
SKIPPABLE = b"\x50\x2a\x4d\x18" + struct.pack("<I", 8) + b"JUNKDATA"


def _load(root: Path, binding: str, extra: str | None):
    if extra:
        sys.path.insert(0, extra)
    if binding == "ctypes-libzstd":
        sys.modules["zstandard"] = None            # type: ignore[assignment]
        sys.modules["compression"] = None          # type: ignore[assignment]
    elif binding == "compression.zstd":
        sys.modules["zstandard"] = None            # type: ignore[assignment]
    for name in ("mesh", "mesh.data", "mesh.runtime", "mesh.runtime.trunk_syncer"):
        mod = types.ModuleType(name)
        mod.__path__ = []                          # type: ignore[attr-defined]
        sys.modules[name] = mod
    out = []
    for name, rel in (("mesh.data.canon_zstd", "mesh/data/canon_zstd.py"),
                      ("mesh.runtime.trunk_syncer.zblob", "mesh/runtime/trunk_syncer/zblob.py")):
        spec = importlib.util.spec_from_file_location(name, root / rel)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        out.append(mod)
    sys.modules["mesh.data"].canon_zstd = out[0]   # type: ignore[attr-defined]
    return out[0], out[1]


def bomb_frame(total: int) -> bytes:
    """A frame that declares NO content size and expands to ``total`` zero bytes (run-length blocks)."""
    block = 1 << 17
    n = total // block
    body = b""
    for i in range(n):
        header = (1 if i == n - 1 else 0) | (1 << 1) | (block << 3)
        body += header.to_bytes(3, "little") + b"\x00"
    return ZSTD_MAGIC + b"\x00" + b"\x58" + body      # no single segment, window 2 MiB


def lying_frame(declared: int) -> bytes:
    """A frame whose header declares ``declared`` bytes of content (8-byte field) and holds one empty block."""
    return ZSTD_MAGIC + b"\xe0" + struct.pack("<Q", declared) + b"\x01\x00\x00"


def _peak(fn):
    tracemalloc.start()
    try:
        try:
            res = fn()
            verdict = ("returned", len(res))
        except Exception as exc:  # noqa: BLE001 - the verdict is what is reported
            verdict = ("raised", type(exc).__name__)
        return verdict, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def main() -> None:
    root, binding = Path(sys.argv[1]), sys.argv[2]
    extra = sys.argv[3] if len(sys.argv) > 3 else None
    req = json.loads(sys.stdin.read() or "{}")
    cz, zb = _load(root, binding, extra)
    res: dict = {"backend": cz.backend_name(), "library": zb.library_identity()}
    if res["backend"] != binding:
        print(json.dumps({"backend": res["backend"], "unavailable": True}))
        return
    numel = 1 << 16
    rng = random.Random(int(req.get("seed", 0)))
    inners = {
        "empty": b"",
        "abcd": b"ABCD",
        "zeros": bytes(70000),
        "random": bytes(rng.getrandbits(8) for _ in range(5000)),
        "mixed": (b"header" * 50 + bytes(rng.getrandbits(8) for _ in range(300))) * 40,
        "multiblock": b"".join(bytes([rng.getrandbits(8)]) * rng.randint(1, 9) for _ in range(80000)),
    }

    def unwrap_verdict(blob: bytes):
        try:
            out = zb.unwrap(blob, numel=numel)
        except zb.ZBlobError:
            return "ZBlobError", None
        except Exception as exc:  # noqa: BLE001
            return "OTHER:" + type(exc).__name__, None
        return "ok", out

    # 1. honest containers of this binding round-trip, and stay byte-identical when written twice
    own = {}
    res["roundtrip"] = {}
    for name, inner in inners.items():
        blob = zb.wrap(inner, 3)
        own[name] = blob
        v, out = unwrap_verdict(blob)
        res["roundtrip"][name] = (v == "ok" and out == inner and zb.wrap(inner, 3) == blob)
    res["own"] = {k: v.hex() for k, v in own.items()}
    res["own_digest"] = {k: __import__("hashlib").sha256(v).hexdigest() for k, v in own.items()}

    # 2. containers written by the other bindings unwrap here to the same bytes
    res["foreign"] = {}
    for name, hx in (req.get("foreign") or {}).items():
        v, out = unwrap_verdict(bytes.fromhex(hx))
        res["foreign"][name] = (v == "ok" and out == inners[name.split("/", 1)[1]])

    # 3. malleability: bytes after the one frame
    res["appended"] = {}
    for name, blob in own.items():
        for what, tail in (("empty_frame", EMPTY_FRAME), ("skippable", SKIPPABLE), ("zero_byte", b"\x00"),
                           ("second_copy", blob[16:])):
            res["appended"][f"{name}+{what}"] = unwrap_verdict(blob + tail)[0]

    # 4. the decompressor itself: bounded whatever the frame says
    bomb = bomb_frame(64 << 20)
    res["bomb"] = {}
    for expected in (0, 1, 4096):
        verdict, peak = _peak(lambda e=expected: cz.decompress(bomb, expected_size=e))
        res["bomb"][str(expected)] = {"verdict": verdict, "peak": peak}
    liar = lying_frame(256 << 20)
    verdict, peak = _peak(lambda: cz.decompress(liar, expected_size=16))
    res["liar"] = {"verdict": verdict, "peak": peak}
    res["empty_expected0"] = None
    try:
        res["empty_expected0"] = cz.decompress(cz.compress(b""), expected_size=0).hex()
    except Exception as exc:  # noqa: BLE001
        res["empty_expected0"] = "raised:" + type(exc).__name__
    try:
        data = bytes(rng.getrandbits(8) for _ in range(3000)) * 3
        res["plain_roundtrip"] = (cz.decompress(cz.compress(data), expected_size=len(data)) == data
                                  and cz.decompress(cz.compress(data)) == data)
    except Exception as exc:  # noqa: BLE001
        res["plain_roundtrip"] = "raised:" + type(exc).__name__

    # 5. fuzz: mutated, truncated, extended and re-headed containers. Every outcome is the inner blob the
    #    header declares (never more than the fragment's cap) or ZBlobError; memory stays near the cap.
    cap = zb.max_raw_bytes(numel)
    bad = []
    accepted_changed = 0
    max_peak = 0
    bases = list(own.items())
    tracemalloc.start()
    for i in range(int(req.get("fuzz", 0))):
        name, blob = bases[rng.randrange(len(bases))]
        b = bytearray(blob)
        op = rng.randrange(6)
        if op == 0 and b:
            for _ in range(rng.randint(1, 4)):
                b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
        elif op == 1:
            del b[rng.randrange(len(b) + 1):]
        elif op == 2:
            b += bytes(rng.getrandbits(8) for _ in range(rng.randint(1, 64)))
        elif op == 3:
            b[8:16] = struct.pack("<Q", rng.choice([0, 1, len(inners[name]) + 1, cap, cap + 1, 2 ** 40, 2 ** 64 - 1]))
        elif op == 4:
            b = bytearray(blob[:16]) + bytearray(rng.choice([bomb, liar, EMPTY_FRAME, SKIPPABLE + blob[16:]]))
            b[8:16] = struct.pack("<Q", rng.choice([0, 1, 4096, 256 << 20]))
        else:
            cut = rng.randrange(16, len(b) + 1)
            b[cut:cut] = bytes(rng.getrandbits(8) for _ in range(rng.randint(1, 16)))
        tracemalloc.reset_peak()
        v, out = unwrap_verdict(bytes(b))
        max_peak = max(max_peak, tracemalloc.get_traced_memory()[1])
        if v == "ok":
            declared = struct.unpack_from("<Q", bytes(b), 8)[0]
            if len(out) != declared or len(out) > cap:
                bad.append([i, op, name, "length", len(out)])
            if bytes(b) != blob:
                accepted_changed += 1
        elif v != "ZBlobError":
            bad.append([i, op, name, v])
    tracemalloc.stop()
    res["fuzz"] = {"cases": int(req.get("fuzz", 0)), "bad": bad[:20], "n_bad": len(bad),
                   "accepted_changed": accepted_changed, "max_peak": max_peak, "cap": cap}
    print(json.dumps(res))


if __name__ == "__main__":
    main()
