"""Sectioned delivery of a head's closure (sealed ``relay_tier_policy.head_sections``).

The signed head is a small fixed-size root: it names every part of its closure by content id. Without
this module every head's commit writes the WHOLE closure into ``heads/delivery/<seq>`` (38 source rows
per relay in the combined cut, the policy copies, the relay set, every dependency) and every relay
reads, hashes and stages all of it again. With the key sealed the elected publisher writes, for a head
whose predecessor it delivered itself, only

- the blobs whose content id was not in the predecessor's closure, and
- for the combined cut and each typed snapshot a ROW DELTA against the predecessor's blob: runs of
  unchanged rows named by position in the base blob, changed and new rows as bytes.

A receiver that holds the predecessor's closure rebuilds each blob, and the rebuilt bytes must hash to
the content id the delivery names; the unchanged head acceptor then fetches every blob by the content id
in the SIGNED head, bundle and dependency vector, so a wrong base or row can only make acceptance fail.
A receiver that holds nothing walks back to the last full delivery (at most ``full_every`` heads).

These bytes confer no authority (as all of ``head_delivery``). No signed document changes; absent key:
nothing here runs.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping

from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D

KEY = "head_sections"
DOC_VERSION = 6
FULL_EVERY_MIN, FULL_EVERY_MAX = 4, 32
MAX_BLOB_BYTES = 4 << 20        # the largest snapshot blob a head may cite (heads.MAX_SNAPSHOT_BYTES)
MAX_ROWS = 65536
MAX_RUNS = 65536
MAX_ENTRIES = 4096              # same inventory bound as a classic delivery document
MAX_CHAIN = 64                  # retained head window

_ROWS_LOCK = threading.Lock()
_ROWS: OrderedDict[bytes, tuple[bytes, ...]] = OrderedDict()
_ROWS_MAX = 8


def validate(value) -> dict:
    """The sealed block: ``{"v": 1, "full_every": 4..32}``, optionally ``"batched_inventory": true|false``
    (the publisher reads the key inventory of each source partition in one request, heads.py), nothing else."""
    if (not isinstance(value, Mapping) or not {"v", "full_every"} <= set(value) <= {"v", "full_every", "batched_inventory"}
            or type(value["v"]) is not int or value["v"] != 1
            or type(value["full_every"]) is not int
            or not FULL_EVERY_MIN <= value["full_every"] <= FULL_EVERY_MAX
            or type(value.get("batched_inventory", False)) is not bool):
        raise DynError(D.RECORD_REJECTED,
                       f"relay_tier_policy.head_sections must be {{v: 1, full_every: {FULL_EVERY_MIN}..{FULL_EVERY_MAX}"
                       "[, batched_inventory: bool]}")
    return dict(value)


def settings(run_object) -> dict | None:
    """The validated sealed block of a run object (or policy copy), or None when it is not sealed."""
    pol = run_object.get("relay_tier_policy") if isinstance(run_object, Mapping) else None
    block = pol.get(KEY) if isinstance(pol, Mapping) else None
    return None if block is None else validate(block)


def _is_rows(value) -> bool:
    return (type(value) is list and bool(value) and all(
        type(row) is dict and set(row) == {"domain", "partition", "k", "row"}
        and all(type(row[k]) is str for k in ("domain", "partition", "k"))
        and type(row["row"]) is bytes for row in value))


def rows_of(cid: bytes, raw: bytes) -> tuple[bytes, ...] | None:
    """The canonical encodings of the rows of a snapshot blob, or None when ``raw`` is not one.

    Only a blob that is exactly ``array header + rows`` is split, so joining the rows gives ``raw`` back.
    """
    with _ROWS_LOCK:
        hit = _ROWS.get(cid)
        if hit is not None:
            _ROWS.move_to_end(cid)
            return hit
    if len(raw) > MAX_BLOB_BYTES:
        return None
    try:
        value = cbor.decode(raw, max_size=MAX_BLOB_BYTES)
    except Exception:  # noqa: BLE001  (not a canonical document: not a snapshot blob)
        return None
    if not _is_rows(value) or len(value) > MAX_ROWS:
        return None
    rows = tuple(cbor.encode(row) for row in value)
    if cbor._head(4, len(rows)) + b"".join(rows) != raw:
        return None
    _remember(cid, rows)
    return rows


def _remember(cid: bytes, rows: tuple[bytes, ...]) -> None:
    with _ROWS_LOCK:
        _ROWS[cid] = rows
        _ROWS.move_to_end(cid)
        while len(_ROWS) > _ROWS_MAX:
            _ROWS.popitem(last=False)


def row_delta(base_rows, new_rows) -> tuple[list[list[int]], list[bytes]]:
    """``(runs, fresh)``: ``runs`` are ``[0, start, count]`` (rows of the base) or ``[1, start, count]``
    (rows of ``fresh``), in the order of the new blob; ``fresh`` are the rows the base does not have."""
    position: dict[bytes, int] = {}
    for n, row in enumerate(base_rows):
        position.setdefault(row, n)
    runs: list[list[int]] = []
    fresh: list[bytes] = []
    for row in new_rows:
        at = position.get(row)
        if at is not None:
            if runs and runs[-1][0] == 0 and runs[-1][1] + runs[-1][2] == at:
                runs[-1][2] += 1
            else:
                runs.append([0, at, 1])
        else:
            fresh.append(row)
            if runs and runs[-1][0] == 1:
                runs[-1][2] += 1
            else:
                runs.append([1, len(fresh) - 1, 1])
    return runs, fresh


def rebuild(base_rows, runs, fresh, *, cid: bytes) -> bytes:
    """The blob a delta describes. Refuses a malformed delta and bytes that do not hash to ``cid``."""
    def require(ok, why):
        if not ok:
            raise DynError(D.RECORD_REJECTED, f"invalid head section delta: {why}")
    require(type(runs) is list and 0 < len(runs) <= MAX_RUNS, "runs")
    require(type(fresh) is list and len(fresh) <= MAX_ROWS
            and all(type(r) is bytes and 0 < len(r) <= MAX_BLOB_BYTES for r in fresh), "rows")
    parts: list[bytes] = []
    used_fresh = 0
    total = 0
    size = 0
    for run in runs:
        require(type(run) is list and len(run) == 3 and all(type(x) is int for x in run), "run shape")
        source, start, count = run
        require(source in (0, 1) and start >= 0 and count >= 1, "run values")
        if source == 0:
            require(start + count <= len(base_rows), "run outside the base")
            chunk = base_rows[start:start + count]
        else:
            # fresh rows are used exactly once, in order: one delta has one encoding
            require(start == used_fresh and start + count <= len(fresh), "fresh rows out of order")
            chunk = fresh[start:start + count]
            used_fresh += count
        total += count
        require(total <= MAX_ROWS, "too many rows")
        for row in chunk:
            size += len(row)
        require(size <= MAX_BLOB_BYTES, "rebuilt blob exceeds the snapshot cap")
        parts.extend(chunk)
    require(used_fresh == len(fresh), "unused fresh row")
    raw = cbor._head(4, total) + b"".join(parts)
    if ids.cid(raw) != cid:
        raise DynError(D.REFUSED_DIGEST, "rebuilt head section differs from its content id")
    _remember(cid, tuple(parts))
    return raw


def build(head: bytes, pointer: bytes, closure: Mapping[bytes, bytes], base: Mapping) -> dict | None:
    """The sectioned delivery document of one head, or None when a full delivery must be written.

    ``base``: ``seq`` and ``full_seq`` of the predecessor's delivery, ``cids`` (its closure's content
    ids), ``blob`` (content id -> bytes of the publisher's store) and ``pairs`` ((new id, base id) of
    the blobs to deliver as row deltas).
    """
    fresh_blobs = {cid: raw for cid, raw in closure.items() if cid not in base["cids"]}
    deltas = []
    for new_cid, base_cid in base.get("pairs", ()):
        raw = fresh_blobs.get(new_cid)
        if raw is None or new_cid == base_cid:
            continue
        base_raw = base["blob"](base_cid)
        if base_raw is None or ids.cid(base_raw) != base_cid:
            return None                    # the receiver could not have the base either
        base_rows, new_rows = rows_of(base_cid, base_raw), rows_of(new_cid, raw)
        if base_rows is None or new_rows is None:
            continue
        runs, rows = row_delta(base_rows, new_rows)
        if sum(len(r) for r in rows) + 8 * len(runs) >= len(raw):
            continue                       # nothing shared with the base: deliver the blob itself
        deltas.append([new_cid, base_cid, runs, rows])
        del fresh_blobs[new_cid]
    if len(fresh_blobs) + len(deltas) > MAX_ENTRIES:
        return None
    return dict(v=DOC_VERSION, head=head, pointer=pointer, base_seq=int(base["seq"]),
                full_seq=int(base["full_seq"]), blobs=[[c, b] for c, b in sorted(fresh_blobs.items())],
                deltas=sorted(deltas, key=lambda d: d[0]))


def check(doc, seq: int) -> dict:
    """Shape of a sectioned delivery document read from the control store for head ``seq``."""
    def require(ok, why):
        if not ok:
            raise DynError(D.RECORD_REJECTED, f"invalid sectioned head delivery: {why}")
    require(isinstance(doc, dict) and set(doc) == {"v", "head", "pointer", "base_seq", "full_seq", "blobs", "deltas"},
            "fields")
    require(type(doc["head"]) is bytes and type(doc["pointer"]) is bytes, "head and pointer")
    require(type(doc["base_seq"]) is int and type(doc["full_seq"]) is int
            and 1 <= doc["full_seq"] <= doc["base_seq"] == seq - 1, "base")
    require(seq - doc["full_seq"] <= MAX_CHAIN, "chain length")
    require(type(doc["blobs"]) is list and type(doc["deltas"]) is list
            and len(doc["blobs"]) + len(doc["deltas"]) <= MAX_ENTRIES, "inventory")
    seen = set()
    for entry in doc["blobs"]:
        if (type(entry) is not list or len(entry) != 2 or not ids.is_cid(entry[0]) or type(entry[1]) is not bytes
                or ids.cid(entry[1]) != entry[0] or entry[0] in seen):
            raise DynError(D.REFUSED_DIGEST, "invalid sectioned head delivery blob entry")
        seen.add(entry[0])
    for entry in doc["deltas"]:
        require(type(entry) is list and len(entry) == 4 and ids.is_cid(entry[0]) and ids.is_cid(entry[1])
                and entry[0] not in seen and entry[0] != entry[1], "delta entry")
        seen.add(entry[0])
    return doc


def apply(doc: dict, base_blob, *, skip_missing: bool = False) -> list[list] | None:
    """``[[cid, bytes], ...]`` of everything the document delivers, the deltas rebuilt from ``base_blob``
    (content id -> bytes or None). None when a base blob is not available (with ``skip_missing``: that
    delta is left out instead); a base whose bytes do not hash to its id, or a rebuilt blob that does not
    hash to its id, is refused."""
    out = [list(entry) for entry in doc["blobs"]]
    delivered = {entry[0]: entry[1] for entry in doc["blobs"]}
    for cid, base_cid, runs, rows in doc["deltas"]:
        base_raw = delivered.get(base_cid)
        if base_raw is None:
            base_raw = base_blob(base_cid)
        if base_raw is None:
            if skip_missing:
                continue
            return None
        if ids.cid(base_raw) != base_cid:
            raise DynError(D.REFUSED_DIGEST, "head section base differs from its content id")
        base_rows = rows_of(base_cid, base_raw)
        if base_rows is None:
            raise DynError(D.RECORD_REJECTED, "head section base is not a snapshot blob")
        out.append([cid, rebuild(base_rows, runs, rows, cid=cid)])
    return out


def delivered(doc: dict, seq: int, local) -> tuple[dict, bool]:
    """What ONE sectioned delivery carries by itself, as a classic document, and whether that is all of it.

    For a relay that catches up over several heads: each intermediate head's own new blobs (its CRL among
    them) and the blobs it can rebuild from the relay's store, without reading earlier deliveries, which
    may be pruned. False when a delta had no base in ``local``.
    """
    check(doc, seq)
    blobs = apply(doc, local, skip_missing=True)
    complete = len(blobs) == len(doc["blobs"]) + len(doc["deltas"])
    return dict(v=1, head=doc["head"], pointer=doc["pointer"], blobs=sorted(blobs)), complete


def resolve(doc: dict, seq: int, *, read_document, local=None, have_seq=None, page_cids=None) -> dict:
    """A classic delivery document (``v`` 1 or 2) for a sectioned one.

    ``local`` (content id -> bytes or None) with ``have_seq == base_seq``: the receiver holds the
    predecessor's closure, so the result lists only what this head delivers. Otherwise, or when a base
    blob is missing locally, the deliveries back to the last full one are read (``read_document(seq)``
    returns the unexpanded document of an earlier head) and applied in order; the result then lists
    every blob delivered since, a superset of the closure. ``page_cids(document)`` (head_delivery) names
    the state pages a document's head cites.
    """
    check(doc, seq)
    if local is not None and have_seq is not None and have_seq == doc["base_seq"]:
        blobs = apply(doc, local)
        if blobs is not None:
            return dict(v=1, head=doc["head"], pointer=doc["pointer"], blobs=sorted(blobs))
    chain = [doc]
    at = seq
    while True:
        at = chain[-1]["base_seq"]
        earlier = read_document(at)
        if isinstance(earlier, dict) and earlier.get("v") == DOC_VERSION:
            check(earlier, at)
            if len(chain) >= MAX_CHAIN or earlier["full_seq"] != doc["full_seq"]:
                raise DynError(D.RECORD_REJECTED, "sectioned head delivery chain is inconsistent")
            chain.append(earlier)
            continue
        if at != doc["full_seq"]:
            raise DynError(D.RECORD_REJECTED, "sectioned head delivery chain does not end at its full delivery")
        full = earlier
        break
    held = {entry[0]: entry[1] for entry in full["blobs"]}
    for step in reversed(chain):
        applied = apply(step, held.get)
        if applied is None:
            raise DynError(D.RETRY_UNAVAILABLE, "head section base is not in the delivery chain")
        for cid, raw in applied:
            held[cid] = raw
        if len(held) > MAX_ENTRIES:
            raise DynError(D.REFUSED_LIMIT, "sectioned head delivery inventory exceeds the document bound")
    result = dict(v=1, head=doc["head"], pointer=doc["pointer"], blobs=[[c, b] for c, b in sorted(held.items())])
    if full.get("v") == 2 and page_cids is not None:
        # The full delivery left state page bodies to the existing content id follow-ups. Those this head
        # still cites and that no later delivery carried are follow-ups of the result as well.
        cited = page_cids(result)
        left = sorted([cid, size] for cid, size in full["omitted"] if cid in cited and cid not in held)
        if left:
            result.update(v=2, omitted=left)
    return result
