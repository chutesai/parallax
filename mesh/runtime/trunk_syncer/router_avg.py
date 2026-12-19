"""Dense router parameter snapshots. No displacement codec or outer optimizer.

The dedicated fragment shares trunk leases, WAL, checkpoints and deadlines.
Its version advances only for a quorum publication, including an unchanged mean.

Members (NEXT.md section 3, design ruling 2026-09-19 18:50Z): every router's
``gate.weight`` AND its aux-loss-free balancing ``expert_bias``. Both are
fp32 local parameters, bf16 on the wire and as the canonical value, averaged
with equal box weights every H=24 round and exempt from outer LR, momentum,
debt and HQ4. The bias keeps its box-local 1e-3/round nudge between rounds
on top of the installed average (the learner's anchor-move rule re-applies
post-capture nudges exactly like post-capture gate steps); exports carry the
averaged bias (``router_bias_policy=averaged``). Quantile families additionally
carry committed ``qb_beta``; their entire flat packet and publication are fp32
to avoid rounding away beta updates. Adaptive-only families retain their ABI.
"""
from __future__ import annotations

import json
import os
import struct

import torch

FAMILY = "router_avg"
MAGIC = b"RAVG1\0"


def enabled():
    return os.environ.get("MESH_TRUNK_ROUTER_FAMILY", "0") == "1"


def gate_name(name):
    """The differentiable member (the routers' AdamW partition)."""
    return name.endswith("router.gate.weight")


def bias_name(name):
    """The balancing bias: no gradient, nudged once per round, averaged with the gates."""
    return name.endswith("router.expert_bias")


def beta_name(name):
    return name.endswith("router.qb_beta") or name.startswith("qb_beta.")


def wire_dtype(keys):
    """The dtype of a router-family WIRE packet / canonical publication: fp32
    when the family carries the committed quantile beta, bf16 otherwise. Family
    keys only (a beta key means the fragment is the family fragment); stored
    fragments use ``wire_dtype_of`` which reads the layout's recorded classes
    and never the process environment."""
    return torch.float32 if any(beta_name(k) for k in keys) else torch.bfloat16


def wire_dtype_of(layout):
    """The flat dtype of a STORED fragment (pack, export, genesis, hydrate):
    fp32 iff the layout records a beta key in the ``router_avg`` class. Layouts
    that carry no classes (pre-family exports) are bf16. Environment-free, so
    an offline bench process and the trainer read the same bytes the same way."""
    keys = tuple(getattr(layout, "key_order", ()) or ())
    class_of = getattr(layout, "class_of", None)
    if class_of is None:
        return torch.bfloat16
    for key in keys:
        if beta_name(key):
            try:
                if class_of(key) == FAMILY:
                    return torch.float32
            except Exception:  # noqa: BLE001 - a layout without that key's class is a legacy layout
                return torch.bfloat16
    return torch.bfloat16


def family_name(name):
    """Every parameter the family carries (gate weight + balancing bias)."""
    return gate_name(name) or bias_name(name) or beta_name(name)


def encode(values, **identity):
    flat = values.detach().to(device="cpu", dtype=wire_dtype(identity.get("keys", ()))).contiguous().reshape(-1)
    if not bool(torch.isfinite(flat).all()):
        raise ValueError("nonfinite router snapshot")
    header = json.dumps(dict(identity, numel=flat.numel()), sort_keys=True, separators=(",", ":")).encode()
    return MAGIC + struct.pack("<I", len(header)) + header + flat.view(torch.uint8).numpy().tobytes()


def decode(blob):
    """``(header, values)`` of a router snapshot. Every malformed input is a ValueError and nothing else
    (the callers catch only that): the header must be a JSON object whose ``numel`` is a non-negative
    integer and whose ``keys``, when present, is a list of strings."""
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("router snapshot must be bytes")
    if not blob.startswith(MAGIC) or len(blob) < len(MAGIC) + 4:
        raise ValueError("invalid router snapshot magic")
    size = struct.unpack_from("<I", blob, len(MAGIC))[0]
    start = len(MAGIC) + 4
    if size > len(blob) - start:
        raise ValueError("invalid router snapshot header length")
    try:
        meta = json.loads(bytes(blob[start:start + size]))
    except (ValueError, RecursionError) as exc:        # not JSON, not text, or nested past the parser
        raise ValueError(f"invalid router snapshot header: {type(exc).__name__}") from None
    if type(meta) is not dict:
        raise ValueError("invalid router snapshot header: not an object")
    numel = meta.get("numel")
    if type(numel) is not int or numel < 0:
        raise ValueError("invalid router snapshot header: numel")
    keys = meta.get("keys", ())
    if not isinstance(keys, (list, tuple)) or not all(type(k) is str for k in keys):
        raise ValueError("invalid router snapshot header: keys")
    raw = blob[start + size:]
    dtype = wire_dtype(keys)
    if not raw or len(raw) != torch.empty((), dtype=dtype).element_size() * numel:
        raise ValueError("invalid router snapshot length")
    values = torch.frombuffer(bytearray(raw), dtype=dtype).clone()
    if not bool(torch.isfinite(values).all()):
        raise ValueError("nonfinite router snapshot")
    return meta, values


def identity(env):
    return {k: getattr(env, k) for k in (
        "run_epoch", "term", "fragment_id", "version", "node_id", "incarnation", "offer_id",
    )}


def validate_packet(env, blob, view):
    meta, values = decode(blob)
    if any(meta.get(k) != v for k, v in identity(env).items()):
        raise ValueError("router snapshot identity mismatch")
    if meta.get("keys") != list(view.keys) or values.numel() != view.numel:
        raise ValueError("router snapshot geometry mismatch")
    return values


def mean(cohort, view):
    """Equal box weights, including zero snapshots and one-version-old bases."""
    total = torch.zeros(view.numel, dtype=torch.float32)
    nodes = set()
    for env in sorted(cohort.envelopes, key=lambda e: e.node_id):
        if env.node_id in nodes or env.version not in (cohort.version, cohort.version - 1):
            raise ValueError("duplicate or stale router snapshot")
        fresh, debt = cohort.packets[(env.offer_id, FAMILY)]
        if debt:
            raise ValueError("router snapshots cannot carry debt")
        total.add_(validate_packet(env, fresh, view).float())
        nodes.add(env.node_id)
    if not nodes:
        raise ValueError("empty router cohort")
    return total.div_(len(nodes)).to(wire_dtype(view.keys))


def publish_mean(pub, cohort, views, version):
    from mesh.runtime.trunk_syncer.publish import Publication, publication_digest
    value = mean(cohort, views[FAMILY]).to(pub.device)
    blob = encode(value, fragment_id=cohort.fragment_id, version=version,
                  keys=list(views[FAMILY].keys), publication=True)
    return Publication(blob, value, publication_digest(value, views),
                       stats={"router_avg.snapshots": float(len(cohort.envelopes))})


def publish_pinned_mean(pub, cohort, views, version, pins):
    """The replay of a router round the update guards published: `pub + sum(weight_i * disp_i * clip_i)`
    over the record's accepted snapshots in node order, with each snapshot's clip scale and final weight
    read from the record (`pins[offer_id] = (clip, weight)`). The arithmetic of the guarded mean
    (mesh/guards/engine.py `publish_router_mean`, robust_agg `fixed_order_weighted_rows`): the displacement
    in single precision times the clip scale, the rows added one after the other in double precision, one
    rounding to single precision, one add to the published value."""
    import numpy as np

    from mesh.runtime.trunk_syncer.publish import Publication, publication_digest
    view = views[FAMILY]
    pub_f32 = pub.detach().cpu().float().reshape(-1).numpy()
    acc = np.zeros(pub_f32.shape[0], dtype=np.float64)
    used = 0
    for env in sorted(cohort.envelopes, key=lambda e: e.node_id):
        fresh, debt = cohort.packets[(env.offer_id, FAMILY)]
        if debt:
            raise ValueError("router snapshots cannot carry debt")
        if env.offer_id not in pins:
            raise ValueError(f"router snapshot {env.offer_id!r} is accepted in the record and has no pinned weight")
        clip, weight = pins[env.offer_id]
        disp = validate_packet(env, fresh, view).float().numpy() - pub_f32
        # single precision product, stated (the guarded mean clips its rows in single precision)
        acc += np.float64(weight) * (disp * np.float32(clip)).astype(np.float64)
        used += 1
    if not used:
        raise ValueError("empty router cohort")
    value = torch.from_numpy(pub_f32 + acc.astype(np.float32)).to(dtype=wire_dtype(view.keys), device=pub.device)
    blob = encode(value, fragment_id=cohort.fragment_id, version=version, keys=list(view.keys), publication=True)
    return Publication(blob, value, publication_digest(value, views), stats={"router_avg.snapshots": float(used)})


def gate_bf16_publication(publication, views, *, fragment_id, version):
    """Sealed ``legacy_trunk_home.router_gate_bf16``: in an fp32 router family (one that carries the
    committed quantile beta) the PUBLISHED gate weights and balancing biases are bf16 values (the fp32
    mean rounded to nearest even, the canonical value of a family without beta); the beta keys keep their
    fp32 mean. The state stays an fp32 vector, so learners, the digest and the snapshot format are
    unchanged; the low 16 bits of every gate value are zero, so the bit delta of ``router_delta`` through
    zstd carries two bytes less per value. A bf16 family is returned as it came."""
    from mesh.runtime.trunk_syncer.publish import Publication, publication_digest
    view = views[FAMILY]
    value = publication.pub_new
    if value.dtype != torch.float32:
        return publication
    flat = value.detach().reshape(-1).clone()
    for key, off, n in zip(view.keys, view.offsets, view.numels):
        if not beta_name(key):
            flat[off:off + n] = flat[off:off + n].to(torch.bfloat16).to(torch.float32)   # round to nearest even, exact back
    flat = flat.reshape(value.shape).to(value.device)
    blob = encode(flat, fragment_id=fragment_id, version=version, keys=list(view.keys), publication=True)
    stats = dict(publication.stats)
    stats["router_avg.gate_bf16"] = 1.0
    return Publication(blob, flat, publication_digest(flat, views), stats=stats)


# --- exact bit delta of an fp32 state (sealed router_delta; the launch shape's router family is fp32) ---
#
#   "MTRD" | u8 version = 1 | u8 element bytes = 4 | 2 zero bytes | u64 numel |
#   four planes of numel bytes each: byte 3 (most significant) of every element first, then 2, 1, 0, of
#       z[i] = zigzag(bits(new[i]) - bits(old[i]))     (32-bit, wrapping; zigzag(d) = (d << 1) ^ (d >> 31))
#
# A mean that moves a parameter a little changes the low bits of its pattern: the high planes are then
# almost all zero and a standard compressor removes them (the blob is published through zstd,
# ``publication_zstd_level``; alone it is as large as the snapshot). Applying it is one wrapping add per
# element, so the installed state is the new state bit for bit for every fp32 value. A pure function of
# the two states: a replay rebuilds the same bytes.
BIT_DELTA_MAGIC = b"MTRD"
_BIT_HEAD = struct.Struct("<4sBB2xQ")


def is_bit_delta(blob):
    return bytes(blob[:4]) == BIT_DELTA_MAGIC


def _f32_bits(t):
    if t.dtype != torch.float32:
        raise TypeError(f"the bit delta is for fp32 states, got {t.dtype}")
    return t.detach().reshape(-1).cpu().contiguous().view(torch.int32).numpy()


def bit_delta_encode(old, new):
    import numpy as np
    a, b = _f32_bits(old), _f32_bits(new)
    if a.size != b.size:
        raise ValueError(f"numel mismatch: {a.size} != {b.size}")
    d = b - a                                                   # int32, wraps
    z = ((d << 1) ^ (d >> 31)).view(np.uint32)
    planes = z.astype("<u4").view(np.uint8).reshape(-1, 4)
    return _BIT_HEAD.pack(BIT_DELTA_MAGIC, 1, 4, int(a.size)) + b"".join(
        np.ascontiguousarray(planes[:, j]).tobytes() for j in (3, 2, 1, 0))


def bit_delta_apply(old, blob):
    import numpy as np
    blob = bytes(blob)
    if len(blob) < _BIT_HEAD.size:
        raise ValueError("truncated router delta header")
    magic, version, elem, numel = _BIT_HEAD.unpack_from(blob, 0)
    if magic != BIT_DELTA_MAGIC or version != 1 or elem != 4 or blob[6:8] != b"\x00\x00":
        raise ValueError("not a router delta of a known version")
    a = _f32_bits(old)
    if int(numel) != int(a.size):
        raise ValueError(f"router delta addresses {numel} parameters, Pub has {a.size}")
    if len(blob) != _BIT_HEAD.size + 4 * int(numel):
        raise ValueError("router delta length does not match its header")
    planes = np.frombuffer(blob, dtype=np.uint8, offset=_BIT_HEAD.size).reshape(4, int(numel))
    z = np.empty((int(numel), 4), dtype=np.uint8)
    for row, j in enumerate((3, 2, 1, 0)):
        z[:, j] = planes[row]
    z = z.reshape(-1).view("<u4").astype(np.uint32)
    d = ((z >> 1).astype(np.int64) ^ -(z & 1).astype(np.int64)).astype(np.int32)
    out = torch.from_numpy((a + d).astype(np.int32)).view(torch.float32)         # int32, wraps
    return out.to(old.device).reshape(old.shape)


def delta_publication(pub_old, publication, *, mode, zstd_level=0, zstd_library=""):
    """Sealed ``legacy_trunk_home.router_delta``: the router version as the exact change of its state
    instead of the whole snapshot, when that is smaller (``mode`` "auto"; "force" is the replay of a
    record that did). A bf16 family: the exact delta of ``exact_delta.py``, through zstd when
    ``zstd_level`` > 0 and that is smaller again. An fp32 family (committed quantile beta: the launch
    shape): the bit delta above, which only pays through zstd, so without ``zstd_level`` the snapshot
    stays. ``Pub'`` and its digest are the publication's own: only the blob and the statistics that
    describe it differ, with the names ``publish.py`` uses (``xdelta``, ``z``, ``z_raw_bytes``,
    ``zin0``..``zin7``), so a learner installs it and a replay checks it as for every other fragment
    (a replay passes ``zstd_level`` 0 and gets the blob inside the container)."""
    from mesh.runtime.trunk_syncer.publish import Publication
    if mode not in ("auto", "force") or pub_old.dtype != publication.pub_new.dtype:
        return publication
    flat_old = pub_old.detach().reshape(-1)
    flat_new = publication.pub_new.detach().reshape(-1)
    snapshot = bytes(publication.blob)
    stats = dict(publication.stats)
    if pub_old.dtype == torch.bfloat16:
        from mesh.runtime.trunk_syncer import exact_delta as _xd
        stats["xdelta_changed"] = float(int((flat_new.view(torch.int16) != flat_old.view(torch.int16)).sum().item()))
        inner = _xd.encode(flat_old, flat_new, max_bytes=(None if mode == "force" else len(snapshot)))
        pays_alone = True
    elif pub_old.dtype == torch.float32:
        stats["xdelta_changed"] = float(int((flat_new.view(torch.int32) != flat_old.view(torch.int32)).sum().item()))
        inner = bit_delta_encode(flat_old, flat_new) if (mode == "force" or int(zstd_level) > 0) else None
        pays_alone = False
    else:
        return publication
    if inner is None:
        return publication
    blob = inner
    zstats = {}
    if int(zstd_level) > 0:
        from mesh.runtime.trunk_syncer import zblob as _zb
        zb = _zb.wrap(inner, int(zstd_level), library=str(zstd_library or ""))
        if len(zb) < len(inner):
            zstats = {"z": float(int(zstd_level)), "z_raw_bytes": float(len(inner)), **_zb.inner_cid_words(inner)}
            blob = zb
    if mode != "force" and (len(blob) >= len(snapshot) or (not pays_alone and not zstats)):
        return publication
    stats.update(zstats)
    stats["snapshot_bytes"] = float(len(snapshot))
    stats["xdelta"] = 1.0
    stats["bytes"] = float(len(blob))
    out = Publication(blob, publication.pub_new, publication.digest, stats=stats)
    # the update guards' pins of a guarded router mean travel with the publication whatever its blob form:
    # the record's rows are built from them and a replay needs them (publish_pinned_mean)
    pins = getattr(publication, "guard_router_pins", None)
    if pins is not None:
        out.guard_router_pins = pins
    return out


# --- the router fragment under the additive scheme (sealed router_additive) ---
#
# The gate WEIGHTS of the family (the keys ``gate_name`` accepts: 3.9 of 3.93 million values at the launch
# shape) are published as a sparse low-bit additive update with one scale per block of 4,096
# (``pub_additive.py``: the same selection, forms, outlier rule and remainder cap), on the vector of all
# gate spans one after the other in fragment order; what is not published stays with the home as the
# fragment's remainder R (fp32, one value per gate weight; checkpointed with the fragment like every
# remainder). Every other value of the family (the balancing biases, the committed quantile beta: a few
# thousand) is published as its mean, exactly, in fp32.
#
#   "MTRA" | u8 version = 1 | 3 zero bytes | u64 numel | u32 n_spans | u32 additive bytes |
#   n_spans * (u64 offset, u64 count)       the gate spans, ascending, not overlapping, inside the fragment
#   the additive update ("MTAU") of sum(count) values
#   fp32 little endian, one per value outside the spans, in fragment order (finite)
#
# THE PUBLISHED STATE IS A PURE FUNCTION OF THE PREVIOUS PUBLISHED STATE AND THE BLOB (``additive_apply``):
# for the gate spans, new = fp32(pub_additive.apply_bits(bf16(old), update)) where bf16(old) is the bf16
# value nearest to the old fp32 value (round to nearest even on the bit pattern: after the first version
# under the key every published gate IS a bf16 value and the rounding changes nothing); for every other
# value, new = the fp32 value in the blob. The state stays the fp32 vector every learner holds.
#
# WHAT THE HOME PUBLISHES (``additive_publication``), with ``mean`` the round's mean of the snapshots (the
# guarded mean when the update guards are attached), g the gate positions and R the remainder carried in:
#     D  = mean[g] - fp32(bf16(old[g]))          one fp32 subtraction per value
#     V  = D + R                                  one fp32 addition (V = D in the first version)
#     update, new bits = pub_additive.build(bf16(old[g]), V, rule)
#     R' = V - (fp32(new bits) - fp32(bf16(old[g])))        then the rule's remainder cap, if sealed
# so published gates plus remainder is the mean plus the remainder carried in: nothing is dropped but what
# the cap drops, and that is in the record. The home's exact state is never rounded to bf16.
ADD_MAGIC = b"MTRA"
_ADD_HEAD = struct.Struct("<4sB3xQII")


def gate_spans(view):
    """(offset, count) of every gate weight tensor of the family, in fragment order."""
    return sorted((int(off), int(n)) for key, off, n in zip(view.keys, view.offsets, view.numels) if gate_name(key))


def is_additive(blob):
    return bytes(blob[:4]) == ADD_MAGIC


def _check_spans(numel, spans):
    end = 0
    for off, n in spans:
        if n < 1 or off < end or off + n > numel:
            raise ValueError("router additive spans are not ascending, disjoint and inside the fragment")
        end = off + n


def additive_encode(numel, spans, add_blob, raw_f32):
    import numpy as np
    spans = [(int(o), int(n)) for o, n in spans]
    _check_spans(int(numel), spans)
    raw = np.ascontiguousarray(raw_f32, dtype="<f4")
    if int(raw.size) != int(numel) - sum(n for _o, n in spans):
        raise ValueError("router additive blob: one exact value per position outside the gate spans")
    return (_ADD_HEAD.pack(ADD_MAGIC, 1, int(numel), len(spans), len(add_blob))
            + b"".join(struct.pack("<QQ", o, n) for o, n in spans) + bytes(add_blob) + raw.tobytes())


def additive_parse(blob, numel):
    """(spans, additive update bytes, exact fp32 values) of a well-formed router additive blob for a
    fragment of ``numel`` values; ValueError for every other byte string, before anything is allocated."""
    import numpy as np
    blob = bytes(blob)
    if len(blob) < _ADD_HEAD.size:
        raise ValueError("truncated router additive header")
    magic, version, n_all, n_spans, n_add = _ADD_HEAD.unpack_from(blob, 0)
    if magic != ADD_MAGIC or version != 1 or blob[5:8] != b"\x00\x00\x00":
        raise ValueError("not a router additive update of a known version")
    if int(n_all) != int(numel):
        raise ValueError(f"router additive update addresses {n_all} values, Pub has {numel}")
    if n_spans < 1 or n_spans > 4096 or _ADD_HEAD.size + 16 * n_spans + n_add > len(blob):
        raise ValueError("router additive header does not fit the blob")
    spans = [struct.unpack_from("<QQ", blob, _ADD_HEAD.size + 16 * i) for i in range(n_spans)]
    spans = [(int(o), int(n)) for o, n in spans]
    _check_spans(int(numel), spans)
    n_raw = int(numel) - sum(n for _o, n in spans)
    start = _ADD_HEAD.size + 16 * n_spans
    if len(blob) != start + n_add + 4 * n_raw:
        raise ValueError("router additive length does not match its header")
    raw = np.frombuffer(blob, dtype="<f4", count=n_raw, offset=start + n_add)
    if not bool(np.isfinite(raw).all()):
        raise ValueError("nonfinite router value")
    return spans, blob[start:start + n_add], raw


def _split(flat_np, spans):
    """(gate values one span after the other, mask of the gate positions)."""
    import numpy as np
    mask = np.zeros(flat_np.size, dtype=bool)
    for off, n in spans:
        mask[off:off + n] = True
    return flat_np[mask], mask


def additive_apply(pub_old, blob):
    """``Pub_new`` (a NEW fp32 tensor on the device and with the shape of ``pub_old``)."""
    import numpy as np
    from mesh.runtime.trunk_syncer import pub_additive as _pa
    if pub_old.dtype != torch.float32:
        raise TypeError(f"the router additive update is for fp32 states, got {pub_old.dtype}")
    old = pub_old.detach().reshape(-1).cpu().contiguous().numpy()
    spans, add_blob, raw = additive_parse(blob, int(old.size))
    gates, mask = _split(old, spans)
    new_bits = _pa.apply_bits(_pa.bf16_rne(gates), add_blob)             # refuses an update of another size
    out = np.empty(old.size, dtype=np.float32)
    out[mask] = (new_bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
    out[~mask] = raw
    return torch.from_numpy(out).to(pub_old.device).reshape(pub_old.shape)


def additive_publication(pub_old, publication, views, *, residual, rule, fragment_id, version, zstd_level=0,
                         zstd_library=""):
    """Sealed ``legacy_trunk_home.router_additive``: the router version as an additive update of the gate
    weights with a home remainder (see the text above). ``publication`` is the round's mean
    (``publish_mean`` or the guarded mean); ``residual`` the remainder carried in (None in the first
    version); ``rule`` a ``pub_additive.PublicationAdditive``. Returns a Publication whose ``residual_new``
    is the remainder to carry. A family that is not fp32 on the wire halts (it has no fp32 state to keep
    the exact values of the other keys in)."""
    import numpy as np
    from mesh.runtime.trunk_syncer import pub_additive as _pa
    from mesh.runtime.trunk_syncer.merge import f64_dot, f64_norm
    from mesh.runtime.trunk_syncer.publish import Publication, publication_digest
    view = views[FAMILY]
    mean = publication.pub_new
    stats = dict(publication.stats)
    if pub_old.dtype != torch.float32 or mean.dtype != torch.float32:
        stats["halt"] = "router_additive_needs_fp32_family"
        return Publication(b"", pub_old, publication_digest(pub_old, views), stats=stats,
                           verdict="noop:halt:router_additive_needs_fp32_family")
    spans = gate_spans(view)
    if not spans:
        stats["halt"] = "router_additive_no_gate_keys"
        return Publication(b"", pub_old, publication_digest(pub_old, views), stats=stats,
                           verdict="noop:halt:router_additive_no_gate_keys")
    old = pub_old.detach().reshape(-1).cpu().contiguous().numpy()
    mean_np = mean.detach().reshape(-1).cpu().contiguous().numpy()
    old_g, mask = _split(old, spans)
    mean_g, _ = _split(mean_np, spans)
    old_bits = _pa.bf16_rne(old_g)
    old32 = (old_bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
    step = mean_g - old32                                                    # one fp32 subtraction
    prev = None if residual is None else residual.detach().reshape(-1).cpu().contiguous().numpy()
    if prev is not None and prev.size != step.size:
        raise ValueError("router remainder has wrong geometry")
    values = step if prev is None else step + prev                           # one fp32 addition
    add_blob, new_bits_i16, info = _pa.build(old_bits, values, rule)
    new32 = (new_bits_i16.view(np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)
    disp = new32 - old32
    rem = values - disp
    vv = f64_dot(values, values)
    share = (1.0 - f64_dot(rem, rem) / vv) if vv > 0.0 else 0.0
    rem, cap_stats = _pa.cap_remainder(rem, 0.0 if prev is None else f64_norm(prev), f64_norm(step), rule)
    flat = np.empty(old.size, dtype=np.float32)
    flat[mask] = new32
    flat[~mask] = mean_np[~mask]
    inner = additive_encode(int(old.size), spans, add_blob, mean_np[~mask])
    for k, v in rule.stats().items():
        stats[f"router_avg.{k}"] = v
    stats.update({"router_avg.xadd_carried": float(info["carried"]), "router_avg.xadd_side": float(info["side"]),
                  "router_avg.xadd_eligible": float(info["eligible"]), "router_avg.xadd_energy_share": share,
                  "router_avg.xadd_step_norm": f64_norm(step), "router_avg.update_norm": f64_norm(values),
                  "xdelta_changed": float(info["changed"]), "residual_norm": f64_norm(rem),
                  "residual_max_abs": float(np.abs(rem).max()) if rem.size else 0.0, "numerical_carry": 1.0})
    if "outliers" in info:
        stats["router_avg.xadd_outliers"] = float(info["outliers"])
    for k, v in cap_stats.items():
        stats[f"router_avg.{k}"] = v
    blob = inner
    if int(zstd_level) > 0:
        from mesh.runtime.trunk_syncer import zblob as _zb
        zb = _zb.wrap(inner, int(zstd_level), library=str(zstd_library or ""))
        if len(zb) < len(inner):
            stats.update({"z": float(int(zstd_level)), "z_raw_bytes": float(len(inner)), **_zb.inner_cid_words(inner)})
            blob = zb
    stats["bytes"] = float(len(blob))
    new = torch.from_numpy(flat).to(pub_old.device).reshape(pub_old.shape)
    out = Publication(blob, new, publication_digest(new, views), stats=stats)
    out.residual_new = torch.from_numpy(np.ascontiguousarray(rem, dtype=np.float32))
    pins = getattr(publication, "guard_router_pins", None)
    if pins is not None:
        out.guard_router_pins = pins
    return out
