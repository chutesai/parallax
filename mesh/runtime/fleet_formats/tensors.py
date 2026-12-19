"""Buffer view of dyn_ownership.state's existing I-B3.6-S4 typed profile.

The canonical encoder is mesh.wire.cbor. These adapters retain the existing
typed nodes, including nested byte strings, rather than define another format.
Tensor values are opaque bits; only bookkeeping floats require finiteness.
"""

import math
import struct
import sys
import threading
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache

from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D


ITEMSIZE = dict(float32=4, float64=8, float16=2, bfloat16=2,
                int64=8, int32=4, int16=2, int8=1, uint8=1, bool=1)

_unpack_request = ContextVar('native_typed_checkpoint_read', default=None)


class TypedDecodeCache:
    """Bounded private parsed metadata, never a validation/authority cache."""
    def __init__(self):
        self._items, self._size, self._lock = OrderedDict(), 0, threading.Lock()

    def get(self, raw):
        with self._lock:
            if raw not in self._items:return False, None
            value = self._items[raw]
            self._items.move_to_end(raw)
        return True, _detached(value)

    def put(self, raw, value):
        # Preserve metadata across tensor upload batches. Large opaque tensor
        # payloads cannot evict the bounded header/index/source parsing work.
        if not 4096 < len(raw) <= 8 << 20 or type(value) not in (dict,tuple,list):return
        private = _detached(value)
        with self._lock:
            if raw in self._items:return
            while self._items and (len(self._items) >= 2048 or self._size+len(raw) > 8 << 20):
                previous, _ = self._items.popitem(last=False)
                self._size -= len(previous)
            self._items[raw] = private
            self._size += len(raw)


@contextmanager
def unpacking_scope(*, shared=None):
    """Reuse pure typed parsing within one original native request only.

    Every use still checks complete canonical re-encoding. Mutable containers
    are private copies; this retains neither schema nor authority decisions.
    The default public decoder remains uncached. Local reuse is bounded by
    2048 entries and 2 MiB of encoded bytes. An explicit per-disk staged cache
    separately keeps at most 2048 metadata containers / 8 MiB of encoded bytes.
    """
    if _unpack_request.get() is not None and _unpack_request.get()[2] == threading.get_ident():
        yield
        return
    require(shared is None or type(shared) is TypedDecodeCache, 'typed parse cache required')
    token = _unpack_request.set([OrderedDict(), 0, threading.get_ident(), shared])
    try:
        with cbor.decoding_scope():
            yield
    finally:
        _unpack_request.reset(token)


def _detached(value):
    kind = type(value)
    # Hashable decoded keys and set members contain only immutable typed
    # leaves or tuples of them. Lists and maps can still nest in tuple values.
    if kind is dict:return {k:_detached(v) for k,v in value.items()}
    if kind is set:return value.copy()
    if kind is list:return [_detached(v) for v in value]
    if kind is tuple:return tuple(_detached(v) for v in value)
    # Only original decoder values enter the cache: exact immutable scalars
    # and frozen TensorBytes with immutable shape and data.
    return value


def require(condition, message, status=D.RECORD_REJECTED):
    if not condition:
        raise DynError(status, message)


def _layout(dtype, shape):
    require(type(dtype) is str and dtype in ITEMSIZE, 'unsupported exact tensor dtype')
    require(type(shape) is tuple and all(type(n) is int and n >= 0 for n in shape),
            'tensor shape must be a tuple of nonnegative integers')


@dataclass(frozen=True)
class TensorLayout:
    dtype: str
    shape: tuple[int, ...]

    def __post_init__(self):
        _layout(self.dtype, self.shape)


@dataclass(frozen=True)
class TensorSpec:
    """Receiver-pinned name and axis meanings, outside the existing leaf bytes."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    axes: tuple[str, ...]

    def __post_init__(self):
        _layout(self.dtype, self.shape)
        require(type(self.name) is str and bool(self.name), 'tensor name required')
        require(type(self.axes) is tuple and len(self.axes) == len(self.shape)
                and all(type(axis) is str and axis for axis in self.axes)
                and len(set(self.axes)) == len(self.axes), 'one distinct axis meaning per dimension required')


@dataclass(frozen=True)
class TensorBytes:
    dtype: str
    shape: tuple[int, ...]
    data: bytes

    def __post_init__(self):
        _layout(self.dtype, self.shape)
        require(type(self.data) is bytes, 'tensor snapshot must be immutable bytes')
        require(len(self.data) == math.prod(self.shape) * ITEMSIZE[self.dtype],
                'tensor byte length differs from shape')


def capture(spec, buffer, *, byteorder, layout, raw_byte_view=False):
    """Copy an explicitly LE, C-contiguous CPU buffer without numeric conversion.

    BF16 callers supply raw uint16/uint8 views. Device buffers must first be
    materialized by their owning backend. A one-byte view of a multibyte dtype
    requires raw_byte_view=True, after require_spec against receiver metadata.
    This is an explicit reinterpretation contract, never a dtype inference.
    """
    require(isinstance(spec, TensorSpec), 'pinned tensor descriptor required')
    require(type(raw_byte_view) is bool, 'raw byte view declaration must be boolean')
    require(byteorder == 'little' and layout == 'C', 'only contiguous LE tensor bytes supported')
    try:
        view = memoryview(buffer)
        require(view.c_contiguous, 'strided buffer requires explicit backend materialization')
        require(not view.format.startswith(('>', '!')), 'big endian buffer refused')
        require(view.itemsize == 1 or view.format.startswith('<') or sys.byteorder == 'little',
                'native multibyte buffer is not LE')
        formats = dict(float32={'f'}, float64={'d'}, float16={'e'}, bfloat16={'H'},
                       int64={'q', 'l'}, int32={'i', 'l'}, int16={'h'}, int8={'b'},
                       uint8={'B'}, bool={'?'})
        require((raw_byte_view and view.itemsize == 1) or (view.itemsize == ITEMSIZE[spec.dtype]
                and view.format.lstrip('@=<>!') in formats[spec.dtype]),
                'typed CPU view differs from declared tensor dtype; supply an explicit raw byte view')
        raw = view.cast('B').tobytes()
    except (TypeError, ValueError) as exc:
        raise DynError(D.RECORD_REJECTED, 'CPU byte buffer required') from exc
    return TensorBytes(spec.dtype, spec.shape, raw)


def require_spec(actual, expected):
    require(isinstance(actual, TensorSpec) and isinstance(expected, TensorSpec) and actual == expected,
            'tensor name/dtype/shape/orientation differs from pinned receiver', D.REFUSED_BINDING)


def _tree(value):
    # This backend-free implementation is intentionally pinned to state.py by
    # fin_formatfix's recursive/dtype/malformed compatibility matrix. Any change
    # to either profile must pass both directions, not just refresh source pins.
    if isinstance(value, TensorBytes):
        return ['tensor', value.dtype, list(value.shape), value.data]
    if type(value) is float:
        require(math.isfinite(value), 'nonfinite bookkeeping float')
        return ['f64', struct.pack('>d', value)]
    if value is None:
        return ['none']
    if type(value) in (str, bytes, int, bool):
        return ['scalar', value]
    if isinstance(value, (list, tuple, set)):
        items = [pack(v) for v in value]
        if isinstance(value, set):
            items.sort()
        return [type(value).__name__, items]
    if isinstance(value, dict):
        pairs = [[pack(k), pack(v)] for k, v in value.items()]
        pairs.sort(key=lambda pair: pair[0])
        return ['map', pairs]
    raise DynError(D.RECORD_REJECTED, f'unsupported exact value {type(value).__name__}')


@lru_cache(maxsize=4096)
def _metadata_scalar(kind, value):
    # Exact immutable scalar encoding only. The type is part of the key so
    # True/1 and False/0 retain their different original typed wire bytes.
    # No container, tensor, decoder result or validation verdict enters here.
    return cbor.encode(_tree(value))


@lru_cache(maxsize=4096)
def _metadata_axes(value):
    return cbor.encode(_tree(value))


@lru_cache(maxsize=4096)
def _metadata_spec(dtype, shape):
    return cbor.encode(_tree((dtype, shape)))


# These typed containers hold canonical CBOR byte strings, including map
# keys and values. Encode the small fixed headers once, leaving arbitrary
# keys, tensor descriptors and non-native Python types on the usual profile.
_TYPED_PREFIX = {name: cbor._head(4, 2) + cbor.encode(name)
                 for name in ('scalar', 'list', 'tuple', 'set', 'map')}
_SHORT_BSTR = tuple(cbor._head(2, n) for n in range(256))
_PAIR = cbor._head(4, 2)


def _bstr(raw):
    length = len(raw)
    return (_SHORT_BSTR[length] if length < 256 else cbor._head(2, length)) + raw


def _pack_children(value, kind):
    if kind is dict:
        ordered = sorted(((pack(k), pack(v)) for k, v in value.items()), key=lambda pair: pair[0])
        children = (_PAIR + _bstr(k) + _bstr(v) for k, v in ordered)
        name = 'map'
    else:
        elements = (pack(item) for item in value)
        if kind is set:
            elements = sorted(elements)
        children = (_bstr(item) for item in elements)
        name = kind.__name__
    return _TYPED_PREFIX[name] + cbor._head(4, len(value)) + b''.join(children)


def pack(value):
    kind=type(value)
    if ((kind is str and len(value)<=128) or kind is bool or value is None
            or (kind is int and -(1<<64)<=value<(1<<64))):
        return _metadata_scalar(kind,value)
    # Exact immutable shape/layout atoms recur in complete native headers.
    # These contain no mutable children, payloads or validation decisions.
    if kind is tuple:
        if len(value) <= 8 and all(type(n) is int and 0 <= n < (1 << 64) for n in value):
            return _metadata_axes(value)
        if (len(value) == 2 and type(value[0]) is str and value[0] in (*ITEMSIZE, 'uint32') and
                type(value[1]) is tuple and len(value[1]) <= 8 and
                all(type(n) is int and 0 <= n < (1 << 64) for n in value[1])):
            return _metadata_spec(*value)
    if kind is bytes:
        return _TYPED_PREFIX['scalar'] + _bstr(value)
    if kind in (tuple, list, set, dict):
        return _pack_children(value, kind)
    tree=_tree(value)
    # Containers have fixed typed-array layouts (depth at most three); every
    # child is already independently packed into immutable bytes. Float bits
    # have passed _tree's original finiteness check. Arbitrary caller values
    # and subclasses retain the public encoder and its full profile checks.
    private=kind is float
    if kind is TensorBytes:
        private=(type(tree[1]) is str and tree[1].isascii() and type(tree[3]) is bytes
            and all(type(n) is int and -(1<<64)<=n<(1<<64) for n in tree[2]))
    return cbor._encode_profile(tree) if private else cbor.encode(tree)


def _value(node):
    require(isinstance(node, list) and node, 'invalid typed value')
    tag = node[0]
    require(type(tag) is str, 'invalid typed tag')
    if tag == 'none':
        require(len(node) == 1, 'invalid none')
        return None
    if tag == 'tensor':
        require(len(node) == 4 and type(node[2]) is list, 'invalid tensor descriptor')
        return TensorBytes(node[1], tuple(node[2]), node[3])
    require(len(node) == 2, 'invalid typed value arity')
    data = node[1]
    if tag == 'scalar':
        require(data is None or type(data) in (str, bytes, int, bool), 'invalid scalar')
        return data
    if tag == 'f64':
        require(type(data) is bytes and len(data) == 8, 'invalid f64')
        value = struct.unpack('>d', data)[0]
        require(math.isfinite(value), 'nonfinite bookkeeping float')
        return value
    if tag in ('tuple', 'list', 'set'):
        require(isinstance(data, list), 'invalid sequence')
        values = [unpack(v) for v in data]
        return {'tuple': tuple, 'list': list, 'set': set}[tag](values)
    require(tag == 'map' and isinstance(data, list), 'invalid map')
    require(all(isinstance(p, list) and len(p) == 2 for p in data), 'invalid map pair')
    result = {unpack(k): unpack(v) for k, v in data}
    require(len(result) == len(data), 'duplicate exact map key')
    return result


def _check_inverse(value, raw):
    # The optional installed encoder can compare complete nested child
    # encodings directly in their original byte spans. On any mismatch or
    # unsupported type the ordinary exact encoder owns the refusal.
    match = getattr(cbor._native_container_encode, 'typed_matches', None)
    if match is not None and type(value) in (dict, tuple, list) and match(value, raw):
        return
    if match is not None and type(value) is dict and len(raw) > 4096:
        # A header may mix a large scalar-only directory with warm tensors.
        # Check each canonical child span so an unsupported tensor does not
        # force re-encoding every unrelated directory entry in Python.
        node = cbor.decode(raw)
        require(type(node) is list and len(node) == 2 and node[0] == 'map' and
                type(node[1]) is list and len(node[1]) == len(value), 'noncanonical typed map')
        children = sorted(((pack(key), item) for key, item in value.items()), key=lambda p: p[0])
        for (encoded, item), pair in zip(children, node[1], strict=True):
            require(type(pair) is list and len(pair) == 2 and pair[0] == encoded and
                    type(pair[1]) is bytes, 'noncanonical typed map child')
            _check_inverse(item, pair[1])
        return
    if type(value) in (TensorBytes, dict, list, tuple, set):
        # Rebuild the same typed tree, including canonical child ordering.
        # Compare its full encoding directly with the received bytes.
        exact = cbor._profile_equal(_tree(value), raw)
    else:
        exact = pack(value) == raw
    require(exact, 'noncanonical typed value')


def unpack(raw):
    require(type(raw) is bytes, 'typed payload must be immutable bytes')
    try:
        scope = _unpack_request.get()
        if scope is not None and scope[2] != threading.get_ident():scope = None
        if scope is not None and raw in scope[0]:
            scope[0].move_to_end(raw)
            value = _detached(scope[0][raw])
            _check_inverse(value, raw)
            return value
        if scope is not None and scope[3] is not None:
            found, value = scope[3].get(raw)
            if found:
                _check_inverse(value, raw)
                return value
        value = _value(cbor.decode(raw))
        _check_inverse(value, raw)
        if scope is not None and len(raw) <= 2 << 20:
            while scope[0] and (len(scope[0]) >= 2048 or scope[1]+len(raw) > 2 << 20):
                old, _ = scope[0].popitem(last=False)
                scope[1] -= len(old)
            scope[0][raw] = _detached(value)
            scope[1] += len(raw)
        if scope is not None and scope[3] is not None:scope[3].put(raw, value)
        return value
    except (TypeError, KeyError, ValueError) as exc:
        raise DynError(D.RECORD_REJECTED, 'invalid exact typed value') from exc
