"""Pure-numpy pair48 ternary word generation for the synthetic fine3 bank.

Each uint32 word packs 16 ternary codes (2 bits each, code = value + 1 as in
ternary.pack2). Per group of 8 consecutive K elements exactly 2 of the 4
adjacent pairs are active; active elements are +/-1 with uniform sign. This
matches the distribution of ternary.paired_ternary, but words are drawn from
the 9,216 valid 16-element templates so a 62B-parameter bank can be generated
as one index draw per word instead of per element.
"""
import numpy as np


def _group8_patterns():
    # 6 choices of 2 active pairs out of 4, times 16 sign assignments for the
    # 4 active elements = 96 patterns, each an array of 8 codes.
    patterns = []
    for mask in range(16):
        if bin(mask).count("1") != 2:
            continue
        active = [j for j in range(4) if mask >> j & 1]
        for signs in range(16):
            codes = np.ones(8, dtype=np.uint32)  # code 1 == value 0
            for slot, pair in enumerate(active):
                for offset in range(2):
                    bit = (signs >> (2 * slot + offset)) & 1
                    codes[2 * pair + offset] = 2 if bit else 0  # +1 / -1
            patterns.append(codes)
    return np.stack(patterns)


def word_templates():
    """All 9,216 valid packed uint32 words (two group-8 patterns per word)."""
    groups = _group8_patterns()  # [96, 8] codes
    weights = (2 * np.arange(8, dtype=np.uint32))
    lo = np.bitwise_or.reduce(groups << weights, axis=-1)  # [96]
    return (lo[:, None] | (lo[None, :] << np.uint32(16))).reshape(-1)


def make_words(rng, experts, rows, cols, chunk_experts=12):
    """Random packed words [experts, rows, cols // 16] as a list of chunks."""
    if cols % 16:
        raise ValueError("packed axis must be divisible by 16")
    templates = word_templates()
    chunks = []
    for e0 in range(0, experts, chunk_experts):
        e1 = min(experts, e0 + chunk_experts)
        idx = rng.integers(0, templates.size, size=(e1 - e0, rows, cols // 16))
        chunks.append(templates[idx])
    return chunks


def unpack_values(words):
    """Decode packed words to int8 ternary values (test helper)."""
    words = np.asarray(words, dtype=np.uint32)
    codes = (words[..., None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    values = codes.astype(np.int16) - 1
    return values.reshape(*words.shape[:-1], words.shape[-1] * 16).astype(np.int8)
