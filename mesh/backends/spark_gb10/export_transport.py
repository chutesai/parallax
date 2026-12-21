"""What a trusted export does NOT have to carry for a learner to restore its checkpoint.

The checkpoint manifest is unchanged: it names every tensor of the state by the sha256 of its
chunks, and the restore still compares the whole resident state with it.  An export made with
a sealed ``model.join_transport`` adds one authenticated document, the transport, that says for
some of those chunks how a joiner obtains them without the export storing them as they are:

``derived``
    A tensor whose bytes are a named, fixed function of other tensors of the same manifest.
    Its chunks are not in the export.  The joiner computes the tensor from the source tensors'
    chunks (each checked against its sha256 as always), cuts it into chunks, and uses them only
    if they have exactly the digests the manifest lists; otherwise the restore is refused.
    Rules:
    - ``offnode-rows-from-bank-v1``: the coordinator's copy of an expert bank (the rows this
      learner holds off-node, in the coordinator's 2-bit coding) from the bank object.
    - ``factor-rows-v1``: a runtime's wire reference (one row per expert: its four adapter
      factors, flattened, side by side) from the adapter factors.  True at genesis; in a later
      checkpoint the exporter finds the digests differ and carries the chunks.
``encoded``
    A chunk stored in another, shorter, exactly invertible coding (``ternary-mixed-v1``,
    mesh/runtime/fleet_formats/ternary_chunk.py).  The joiner fetches the encoded payload,
    decodes it, rebuilds the chunk and checks its sha256 against the manifest's digest.

The exporter declares a derivation only after computing it and finding every digest equal, and
omits a chunk only if no other tensor of the manifest needs it, so the same code serves a
genesis export and any later checkpoint: what is not exact there is simply carried.
"""
from __future__ import annotations

import hashlib
import threading

from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.fleet_formats import ternary_chunk
from mesh.runtime.fleet_formats.torch_checkpoint import REF
from mesh.control import schema as _S
from mesh.wire import cbor as _cbor
from mesh.wire.status import DynStatus as D

VERSION = 1
FEATURE_BANK_COPY = 'bank-copy-derived'
FEATURE_RUNTIME = 'runtime-copies-derived'
FEATURE_TERNARY = 'ternary-mixed'
FEATURES = (FEATURE_BANK_COPY, FEATURE_RUNTIME, FEATURE_TERNARY)      # canonical order
assert FEATURES == _S.JOIN_TRANSPORT_FEATURES
RULE_BANK_ROWS = 'offnode-rows-from-bank-v1'
RULE_FACTOR_ROWS = 'factor-rows-v1'
_RULE_FEATURE = {RULE_BANK_ROWS: FEATURE_BANK_COPY, RULE_FACTOR_ROWS: FEATURE_RUNTIME}
_FACTORS = ('a_up', 'b_up', 'a_dn', 'b_dn')
_BANK_KIND = {('main-ternary2', 'uint8'): 0, ('int8', 'int8'): 1}


def parse_selector(text) -> tuple:
    """'' -> (); 'bank-copy-derived+ternary-mixed' -> its features. Canonical order, no repeats."""
    if text is None or text == '':
        return ()
    if type(text) is not str:
        raise ValueError('join transport selector must be text')
    parts = tuple(text.split('+'))
    if not parts or any(p not in FEATURES for p in parts) or parts != tuple(f for f in FEATURES if f in parts):
        raise ValueError('join transport selector must list known features in order: ' + '+'.join(FEATURES))
    return parts


def selector(features) -> str:
    return '+'.join(features)


def is_ref(value) -> bool:
    return type(value) is dict and set(value) == {REF}


def _ref_key(ref):
    dtype, shape, digests = ref[REF]
    return dtype, tuple(shape), tuple(digests)


def walk_refs(value, path=()):
    """Every (path, reference) of a manifest state tree."""
    if is_ref(value):
        yield path, value
    elif type(value) is dict:
        for key, item in value.items():
            yield from walk_refs(item, path + (key,))
    elif type(value) in (tuple, list):
        for index, item in enumerate(value):
            yield from walk_refs(item, path + (index,))


def at(state, path):
    value = state
    for key in path:
        if type(value) is dict and key in value:
            value = value[key]
        elif type(value) in (tuple, list) and type(key) is int and 0 <= key < len(value):
            value = value[key]
        else:
            return None
    return value


def chunk_prefix(dtype: str, elements: int) -> bytes:
    """The bytes that precede the tensor bytes in a canonical checkpoint chunk."""
    return (_cbor._head(4, 4) + _cbor.encode('tensor') + _cbor.encode(dtype) + _cbor.encode([elements])
            + _cbor._head(2, elements * F.ITEMSIZE[dtype]))


def split_chunk(raw: bytes):
    """(dtype, tensor bytes) of a canonical checkpoint chunk."""
    part = F.unpack(raw)
    F.require(type(part) is F.TensorBytes and len(part.shape) == 1, 'checkpoint chunk schema differs')
    return part.dtype, bytes(part.data)


def decode_chunk(encoding: str, encoded: bytes) -> bytes:
    """The canonical chunk of an encoded payload. The caller checks its sha256."""
    F.require(encoding == ternary_chunk.NAME, 'unknown checkpoint chunk encoding', D.REFUSED_BINDING)
    try:
        payload, kind = ternary_chunk.decode(encoded)
    except ternary_chunk.TernaryChunkError as exc:
        F.require(False, f'encoded checkpoint chunk refused: {exc}', D.REFUSED_DIGEST)
    dtype = 'uint8' if kind == 0 else 'int8'
    return chunk_prefix(dtype, len(payload)) + payload


# -- what may be declared, from the manifest's structure alone ---------------------------------

def bank_sides(state):
    """(bank name, side, reference, source kind) of every bank tensor the mixed coding applies to."""
    for name, bank in state.items():
        if not (type(name) is str and name.startswith('bank_') and type(bank) is dict):
            continue
        for side in ('up', 'down'):
            ref = bank.get(side)
            if is_ref(ref) and type(bank.get('encoding')) is str and type(ref[REF]) is tuple and len(ref[REF]) == 3:
                kind = _BANK_KIND.get((bank.get('encoding'), ref[REF][0]))
                if kind is not None and len(ref[REF][1]) >= 1:
                    yield name, side, ref, kind


def candidates(state, features):
    """Every derivation the features allow for this manifest, as transport entries."""
    out = []
    coordinator = state.get('coordinator')
    if FEATURE_BANK_COPY in features and type(coordinator) is dict and type(coordinator.get('offnode_code_banks')) is dict:
        for key, entry in coordinator['offnode_code_banks'].items():
            bank = state.get('bank_' + str(key))
            if (type(key) is str and type(entry) is dict and is_ref(entry.get('codes')) and type(bank) is dict
                    and is_ref(bank.get('up')) and is_ref(bank.get('down'))
                    and type(entry.get('expert_ids')) in (list, tuple) and entry['expert_ids']
                    and all(type(e) is int and e >= 0 for e in entry['expert_ids'])):
                out.append(dict(rule=RULE_BANK_ROWS, target=('coordinator', 'offnode_code_banks', key, 'codes'),
                                sources=(('bank_' + key, 'up'), ('bank_' + key, 'down'))))
    if FEATURE_RUNTIME in features:
        for name, runtime in state.items():
            if not (type(name) is str and name.startswith('runtime_') and type(runtime) is dict):
                continue
            target = runtime.get('factor_wire_reference')
            sources = [runtime.get(f) for f in _FACTORS]
            if not is_ref(target) or not all(is_ref(s) for s in sources) or len(target[REF][1]) != 2:
                continue
            rows, width = target[REF][1]
            shapes = [s[REF][1] for s in sources]
            if rows > 0 and all(len(s) >= 1 and s[0] == rows for s in shapes) and sum(
                    _prod(s[1:]) for s in shapes) == width and len({s[REF][0] for s in sources}) == 1:
                out.append(dict(rule=RULE_FACTOR_ROWS, target=(name, 'factor_wire_reference'),
                                sources=tuple((name, f) for f in _FACTORS)))
    return out


def _prod(shape):
    total = 1
    for n in shape:
        total *= int(n)
    return total


def compute(entry, state, tensors):
    """The target tensor of one entry from its decoded source tensors (in entry order), or None."""
    import torch
    target = at(state, entry['target'])
    if entry['rule'] == RULE_BANK_ROWS:
        from .join_diet import derive_codes
        subtree = at(state, entry['target'][:-1])
        bank = dict(encoding=at(state, (entry['sources'][0][0], 'encoding')), up=tensors[0], down=tensors[1])
        return derive_codes(bank, subtree['expert_ids'], target)
    if entry['rule'] == RULE_FACTOR_ROWS:
        rows = int(target[REF][1][0])
        return torch.cat([t.reshape(rows, -1).float() for t in tensors], dim=1).to(getattr(torch, target[REF][0]))
    return None


# -- the transport document ---------------------------------------------------------------------

class Transport:
    """A validated transport: which digests are derived (and how), which are stored encoded."""

    def __init__(self, features, derived, encoded, state):
        self.features, self.derived, self.encoded = features, derived, encoded
        targets = {_ref_key(at(state, e['target'])) for e in derived}
        needed = set()
        for _path, ref in walk_refs(state):
            if _ref_key(ref) not in targets:
                needed.update(ref[REF][2])
        # A source of a derivation is always needed, also when its reference equals a target's.
        for entry in derived:
            for source in entry['sources']:
                needed.update(at(state, source)[REF][2])
        self.derived_digests = {d for key in targets for d in key[2]}
        # Absent from the export: a derived tensor's chunk that no other tensor needs.
        self.omitted = self.derived_digests - needed
        # Totals for the life of this object; a restore reports its own share (DietSource).
        self.stats = dict(encoded_chunks_decoded=0, encoded_bytes_fetched=0, decoded_bytes=0)
        self._stats_lock = threading.Lock()

    def document(self):
        return dict(v=VERSION, features=tuple(self.features), derived=tuple(self.derived),
                    encoded={ternary_chunk.NAME: tuple(sorted((bytes.fromhex(k), bytes.fromhex(v))
                                                               for k, v in self.encoded.items()))} if self.encoded else {})


def _plain_entry(entry):
    return dict(rule=entry['rule'], target=tuple(entry['target']), sources=tuple(tuple(s) for s in entry['sources']))


def parse(document, state) -> Transport:
    """Validate an export's transport document against its checkpoint manifest state."""
    F.require(type(document) is dict and set(document) == {'v', 'features', 'derived', 'encoded'}
              and type(document['v']) is int and document['v'] == VERSION
              and type(document['features']) is tuple and document['features']
              and type(document['derived']) is tuple and type(document['encoded']) is dict,
              'export transport schema differs', D.REFUSED_BINDING)
    try:
        features = parse_selector('+'.join(document['features']) if all(
            type(f) is str for f in document['features']) else None)
    except ValueError:
        features = ()
    F.require(features and features == document['features'], 'export transport features differ', D.REFUSED_BINDING)
    allowed = [_plain_entry(e) for e in candidates(state, features)]
    derived = []
    for entry in document['derived']:
        F.require(type(entry) is dict and set(entry) == {'rule', 'target', 'sources'}
                  and type(entry['target']) is tuple and type(entry['sources']) is tuple
                  and all(type(s) is tuple for s in entry['sources']), 'export transport entry differs', D.REFUSED_BINDING)
        plain = _plain_entry(entry)
        F.require(plain in allowed and plain not in derived, 'export transport declares an unknown derivation',
                  D.REFUSED_BINDING)
        derived.append(plain)
    encoded = {}
    F.require(set(document['encoded']) <= {ternary_chunk.NAME}
              and (not document['encoded'] or FEATURE_TERNARY in features), 'export transport encoding differs',
              D.REFUSED_BINDING)
    pairs = document['encoded'].get(ternary_chunk.NAME, ())
    F.require(type(pairs) is tuple and all(
        type(p) is tuple and len(p) == 2 and all(type(b) is bytes and len(b) == 32 for b in p) for p in pairs),
        'export transport encoding table differs', D.REFUSED_BINDING)
    encodable = _encodable_digests(state)
    for canonical, stored in pairs:
        F.require(canonical.hex() in encodable and canonical.hex() not in encoded,
                  'export transport encodes a chunk it may not', D.REFUSED_BINDING)
        encoded[canonical.hex()] = stored.hex()
    transport = Transport(features, tuple(derived), encoded, state)
    F.require(not (set(encoded) & transport.omitted), 'export transport both omits and encodes a chunk',
              D.REFUSED_BINDING)
    return transport


def _encodable_digests(state):
    """Digests referenced only by bank tensors the mixed coding applies to: digest -> source kind."""
    bank = {}
    bank_keys = set()
    for _name, _side, ref, kind in bank_sides(state):
        bank_keys.add(_ref_key(ref))
        for digest in ref[REF][2]:
            bank[digest] = kind
    for _path, ref in walk_refs(state):
        if _ref_key(ref) not in bank_keys:
            for digest in ref[REF][2]:
                bank.pop(digest, None)
    return bank


def require_coverage(transport, state, has_payload) -> None:
    """Every chunk of the manifest is in the export as it is, encoded, or declared derived."""
    for _path, ref in walk_refs(state):
        for digest in ref[REF][2]:
            if digest in transport.omitted:
                continue
            stored = transport.encoded.get(digest, digest)
            F.require(has_payload(stored), 'export lacks a checkpoint chunk its transport does not explain',
                      D.REFUSED_BINDING)


def chunk_reader(transport, read_payload):
    """digest -> canonical chunk bytes, for an export whose payloads are read by their sha256 hex.

    A chunk the transport lists as encoded is fetched in its stored coding and decoded; the caller
    (CheckpointBundle.get) compares the sha256 of what is returned with the digest, as for any chunk.
    """
    def chunk(digest):
        stored = transport.encoded.get(digest)
        if stored is None:
            return read_payload(digest)
        encoded = read_payload(stored)
        raw = decode_chunk(ternary_chunk.NAME, encoded)
        with transport._stats_lock:
            transport.stats['encoded_chunks_decoded'] += 1
            transport.stats['encoded_bytes_fetched'] += len(encoded)
            transport.stats['decoded_bytes'] += len(raw)
        return raw
    return chunk


# -- exporter -------------------------------------------------------------------------------------

def publish(state, features, *, get_chunk, add_payload, tree, decode):
    """Add the checkpoint's chunks to an export under ``features``; return the transport document.

    ``get_chunk(digest)`` reads a canonical chunk of the checkpoint being exported (checked),
    ``add_payload(raw)`` stores one payload and returns its sha256 hex, ``tree`` and ``decode`` are
    the checkpoint module's chunker and tensor decoder.
    """
    features = parse_selector(selector(features))
    F.require(features, 'no join transport feature selected', D.REFUSED_POLICY)

    class _Local:
        get = staticmethod(get_chunk)

    derived = []
    for entry in candidates(state, features):
        tensors = [decode(at(state, source), _Local) for source in entry['sources']]
        try:
            value = compute(entry, state, tensors)
        except (RuntimeError, ValueError, TypeError):
            value = None                      # a layout the rule does not cover: the tensor is carried
        del tensors
        if value is None:
            continue
        actual = tree(value, lambda _digest, _raw: None)
        if is_ref(actual) and _ref_key(actual) == _ref_key(at(state, entry['target'])):
            derived.append(_plain_entry(entry))
    transport = Transport(features, tuple(derived), {}, state)
    encodable = _encodable_digests(state) if FEATURE_TERNARY in features else {}
    done = set()
    counts = dict(chunks=0, canonical_bytes=0, stored_bytes=0, omitted_chunks=0, omitted_bytes=0,
                  encoded_chunks=0, encoded_from_bytes=0, encoded_to_bytes=0)
    sizes = {}
    for _path, ref in walk_refs(state):
        dtype, shape, digests = ref[REF]
        total, per_chunk = _prod(shape), max(1, (8 << 20) // F.ITEMSIZE[dtype])
        for index, digest in enumerate(digests):
            elements = min(per_chunk, total - index * per_chunk)
            sizes[digest] = len(chunk_prefix(dtype, elements)) + elements * F.ITEMSIZE[dtype]
    for _path, ref in walk_refs(state):
        for digest in ref[REF][2]:
            if digest in done:
                continue
            done.add(digest)
            counts['chunks'] += 1
            counts['canonical_bytes'] += sizes[digest]
            if digest in transport.omitted:
                counts['omitted_chunks'] += 1
                counts['omitted_bytes'] += sizes[digest]
                continue
            raw = get_chunk(digest)
            F.require(hashlib.sha256(raw).hexdigest() == digest, 'checkpoint chunk digest differs', D.REFUSED_DIGEST)
            encoded = None
            if digest in encodable:
                dtype, payload = split_chunk(raw)
                encoded = ternary_chunk.encode(payload, encodable[digest])
                if encoded is not None:
                    F.require(decode_chunk(ternary_chunk.NAME, encoded) == raw,
                              'mixed coding does not invert on this chunk', D.REFUSED_DIGEST)
            if encoded is None:
                F.require(add_payload(raw) == digest, 'export stored another chunk', D.REFUSED_DIGEST)
                counts['stored_bytes'] += len(raw)
            else:
                transport.encoded[digest] = add_payload(encoded)
                counts['encoded_chunks'] += 1
                counts['encoded_from_bytes'] += len(raw)
                counts['encoded_to_bytes'] += len(encoded)
                counts['stored_bytes'] += len(encoded)
    counts['derived_tensors'] = len(derived)
    return transport.document(), counts
