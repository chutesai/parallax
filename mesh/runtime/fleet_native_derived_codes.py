"""An expert row's int8 code chunks, rebuilt from the pair form the same row carries.

A row of the MLX native export names each projection's codes twice: as an int8 tensor (one byte
per code, in content-addressed chunks to fetch) and inline as ``pair8`` (9 bits per 8 codes, the
canonical packing).  At the launch shape the int8 tensors are 52.5 GiB of a learner's download and
the pair form, which it has already read with the row, is 7.4 GiB.

``derived_code_chunks`` unpacks the pair form with the product's own unpacker, cuts the codes
exactly as the export writer does, and offers a chunk to the reader only if its CID is the one
the row lists.  A chunk that does not match is left out, so the reader fetches it as before.  The
reader checks the CID of every chunk again, and the loader still compares the re-packed codes
with the pair form and the expert's state checksum with the head-bound one: nothing is trusted
that was not trusted before.
"""
from __future__ import annotations

import math

from mesh.runtime.fleet_formats.tensors import TensorBytes, pack
from mesh.wire import ids

CHUNK_BYTES = 4 << 20   # NativeExportWriter.tensor


def derived_code_chunks(metadata, values, stats=None):
    """``values`` (CID -> packed chunk bytes, or None) plus every derivable code chunk of this row."""
    if type(metadata) is not dict:
        return values
    codes, pairs = metadata.get('codes'), metadata.get('pair8')
    if type(codes) is not dict or type(pairs) is not dict:
        return values
    out = dict(values) if values is not None else {}
    found = False
    for direction, node in codes.items():
        layout = node.get('__native_tensor_v1__') if type(node) is dict else None
        pair = pairs.get(direction)
        if (type(layout) is not dict or layout.get('dtype') != 'int8' or type(pair) is not bytes
                or type(layout.get('shape')) is not tuple or type(layout.get('chunks')) is not tuple):
            continue
        numel = math.prod(layout['shape'])
        wanted = layout['chunks']
        if numel <= 0 or numel % 8 or len(wanted) != (numel + CHUNK_BYTES - 1) // CHUNK_BYTES \
                or len(pair) != (numel // 8 * 9 + 7) // 8:
            continue
        try:
            from mesh.runtime.fleet_owner import pair8_unpack
            raw = pair8_unpack(pair, numel)
        except Exception:
            raw = None
        if type(raw) is not bytes or len(raw) != numel:
            if stats is not None:
                stats['fetched_instead'] += len(wanted)
            continue
        for index, cid in enumerate(wanted):
            if cid in out:
                continue
            part = raw[index * CHUNK_BYTES:(index + 1) * CHUNK_BYTES]
            chunk = pack(TensorBytes('int8', (len(part),), part))
            if ids.cid(chunk) == cid:
                out[cid] = chunk
                found = True
                if stats is not None:
                    stats['chunks'] += 1
                    stats['bytes'] += len(chunk)
            elif stats is not None:
                stats['fetched_instead'] += 1
    if stats is not None and found:
        stats['rows'] += 1
    return out if (found or values is not None) else values
