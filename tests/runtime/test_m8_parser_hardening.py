"""Review finding M8: three parsers of bytes from the network.

1. ``zblob.inner_cid_of_stats`` returns None for a statistic that is not a 32-bit integer (it raised on
   NaN, infinities and strings).
2. ``exact_delta`` refuses a blob whose two reserved header bytes are not zero (two different blobs, two
   content ids, decoded to the same delta).
3. ``router_avg.decode`` raises ValueError and nothing else on any malformed snapshot (callers catch only
   ValueError).
Each has a fuzz pass: only the documented exception, and no output larger than the input allows.
"""
from __future__ import annotations

import json
import math
import random
import struct

import pytest
import torch

from mesh.runtime.trunk_syncer import exact_delta as XD, router_avg as RA, zblob as ZB


# ---------------------------------------------------------------- 1. inner_cid_of_stats

def _stats(words):
    return {f"pub.zin{i}": w for i, w in enumerate(words)}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "abc", "", None, [], {}, b"\x00",
                                 -1.0, 2.0 ** 32, 1.5, complex(1, 1), "nan", "1e400"])
def test_inner_cid_of_stats_returns_none_for_a_word_that_is_not_a_32_bit_integer(bad):
    words = [1.0] * 8
    words[3] = bad
    assert ZB.inner_cid_of_stats(_stats(words)) is None


def test_inner_cid_of_stats_still_reads_what_inner_cid_words_wrote():
    inner = b"some published blob"
    stats = {"pub." + k: v for k, v in ZB.inner_cid_words(inner).items()}
    import hashlib
    assert ZB.inner_cid_of_stats(stats) == "b2:" + hashlib.blake2b(inner, digest_size=32).hexdigest()
    assert ZB.inner_cid_of_stats({}) is None


def test_inner_cid_of_stats_fuzz_never_raises():
    rng = random.Random(8)
    pool = [float("nan"), float("inf"), -0.0, 0, 1, 2 ** 32 - 1, 2 ** 32, -1, 3.5, "7", "x", None, True, b"1",
            [1], 1e308, -1e308, "0x10", " 12 "]
    for _ in range(3000):
        words = [rng.choice(pool) if rng.random() < 0.4 else float(rng.randrange(2 ** 32)) for _ in range(8)]
        out = ZB.inner_cid_of_stats(_stats(words))
        assert out is None or (isinstance(out, str) and len(out) == 3 + 64)


# ---------------------------------------------------------------- 2. exact_delta reserved bytes

def _pair(numel=4096, changes=40, seed=3):
    g = torch.Generator().manual_seed(seed)
    old = torch.randn(numel, generator=g).to(torch.bfloat16)
    new = old.clone()
    idx = torch.randperm(numel, generator=g)[:changes]
    new[idx] = (new[idx].float() * 1.5 + 0.25).to(torch.bfloat16)
    return old, new


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_exact_delta_refuses_nonzero_reserved_header_bytes(seed):
    old, new = _pair(seed=seed, changes=10 * seed * seed)
    blob = XD.encode(old, new)
    assert blob[6:8] == b"\x00\x00"
    assert torch.equal(XD.apply(old, blob).view(torch.int16), new.view(torch.int16))
    for pad in (b"\x01\x00", b"\x00\x01", b"\xff\xff"):
        forged = blob[:6] + pad + blob[8:]
        with pytest.raises(XD.ExactDeltaError):
            XD.apply(old, forged)


def test_exact_delta_fuzz_only_the_documented_error_and_no_second_encoding():
    """A changed blob either is refused or decodes to a DIFFERENT result: no two blobs for one delta."""
    rng = random.Random(5)
    old, new = _pair()
    blob = XD.encode(old, new)
    want = XD.apply(old, blob).view(torch.int16)
    same_result = []
    for i in range(3000):
        b = bytearray(blob)
        op = rng.randrange(4)
        if op == 0:
            b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
        elif op == 1:
            del b[rng.randrange(len(b)):]
        elif op == 2:
            b += bytes(rng.getrandbits(8) for _ in range(rng.randint(1, 9)))
        else:
            off = rng.choice([8, 16, 24, 32])
            b[off:off + 8] = struct.pack("<Q", rng.choice([0, 1, 4096, 4097, 2 ** 31, 2 ** 63, 2 ** 64 - 1]))
        if bytes(b) == blob:
            continue
        try:
            out = XD.apply(old, bytes(b))
        except XD.ExactDeltaError:
            continue
        assert out.numel() == old.numel()
        if torch.equal(out.view(torch.int16), want):
            same_result.append((i, op))
    assert not same_result, f"different bytes decoded to the same delta: {same_result[:10]}"


# ---------------------------------------------------------------- 3. router_avg.decode

def _snapshot(header: bytes, raw: bytes = b"\x00\x00") -> bytes:
    return RA.MAGIC + struct.pack("<I", len(header)) + header + raw


MALFORMED_HEADERS = [
    b"[]", b"null", b"3", b'"x"', b"true",                                # not an object: AttributeError
    b"{}", b'{"keys": []}',                                               # no numel: KeyError
    b'{"numel": "2"}', b'{"numel": null}', b'{"numel": [1]}', b'{"numel": 1.0}', b'{"numel": true}',
    b'{"numel": -1}', b'{"numel": 1e400}',
    b'{"numel": 1, "keys": 5}', b'{"numel": 1, "keys": [1, 2]}', b'{"numel": 1, "keys": [null]}',
    b'{"numel": 1, "keys": {"a": 1}}', b'{"numel": 1, "keys": "router.qb_beta"}',
    b"\xff\xfe\x00{", b"\x80abc", b"{", b"",                              # not JSON / not text
    b"[" * 20000 + b"]" * 20000,                                          # nesting: RecursionError
]


@pytest.mark.parametrize("header", MALFORMED_HEADERS, ids=lambda h: repr(h[:24]))
def test_router_snapshot_with_a_malformed_header_is_a_value_error(header):
    with pytest.raises(ValueError):
        RA.decode(_snapshot(header))


def test_router_snapshot_round_trip_is_unchanged():
    vals = torch.arange(6, dtype=torch.float32).to(torch.bfloat16)
    blob = RA.encode(vals, keys=["a.router.gate.weight"], version=3)
    meta, out = RA.decode(blob)
    assert meta["numel"] == 6 and meta["version"] == 3 and torch.equal(out, vals)
    vals32 = torch.arange(4, dtype=torch.float32)
    meta, out = RA.decode(RA.encode(vals32, keys=["a.router.qb_beta"]))
    assert out.dtype == torch.float32 and torch.equal(out, vals32)


def test_router_snapshot_fuzz_raises_only_value_error():
    rng = random.Random(11)
    good = RA.encode(torch.arange(64, dtype=torch.float32).to(torch.bfloat16), keys=["x.router.gate.weight"], node_id=1)
    json_atoms = [None, True, 1, -1, 2 ** 70, 1.5, "s", [], {}, [1, "a"], {"k": 1}, "router.qb_beta"]
    for _ in range(4000):
        op = rng.randrange(5)
        if op == 0:
            b = bytearray(good)
            for _ in range(rng.randint(1, 3)):
                b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
            blob = bytes(b)
        elif op == 1:
            blob = good[:rng.randrange(len(good))]
        elif op == 2:
            hdr = json.dumps({"numel": rng.choice(json_atoms), "keys": rng.choice(json_atoms)}).encode()
            blob = _snapshot(hdr, bytes(rng.randrange(0, 40)))
        elif op == 3:
            blob = RA.MAGIC + struct.pack("<I", rng.choice([0, 1, 2 ** 31, 2 ** 32 - 1])) + good[10:]
        else:
            blob = _snapshot(bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 30))), bytes(rng.randrange(0, 9)))
        try:
            meta, values = RA.decode(blob)
        except ValueError:
            continue
        assert isinstance(meta, dict) and type(meta["numel"]) is int
        assert values.numel() == meta["numel"] and values.numel() * values.element_size() <= len(blob)
        assert all(math.isfinite(float(v)) for v in values[:4])
