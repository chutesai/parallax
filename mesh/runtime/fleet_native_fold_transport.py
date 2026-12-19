"""Bounded original native fold operands, without dispatch or W6 authority.

The elected source must authenticate the root and the recipient independently.
These content descriptors are local preparation data, not signed wire records.
No certificate, observed output, credentials or caller-selected factory enters
the numerical job. Every served and received fragment repeats source checks.
"""
from dataclasses import fields
from threading import Lock
from types import MappingProxyType
import time

from mesh.control import schema as S
from mesh.runtime.fleet_formats.tensors import pack, unpack
from mesh.runtime.fleet_native_fold_recompute import NativeFoldInputs
from mesh.runtime.fleet_native_recompute_worker import MAX_FILES, MAX_OBJECT
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


KIND = 'native-fold-inputs-v1'
PART_BYTES = 512 << 10
SCALARS = {f.name for f in fields(NativeFoldInputs)} - {'trained', 'evidence'}


def manifest_index(raw):
    require(type(raw) is bytes and S.BULK_BYTES < len(raw) <= MAX_OBJECT, D.REFUSED_LIMIT)
    return dict(v=1, root=ids.cid(raw), size=len(raw), parts=[
        ids.cid(raw[i:i+PART_BYTES]) for i in range(0, len(raw), PART_BYTES)])


def manifest_part(raw, index, cid):
    require(type(raw) is bytes and S.BULK_BYTES < len(raw) <= MAX_OBJECT and
            type(index) is int and 0 <= index < (len(raw)+PART_BYTES-1)//PART_BYTES, D.REFUSED_LIMIT)
    part = raw[index*PART_BYTES:(index+1)*PART_BYTES]
    require(ids.cid(part) == cid, D.REFUSED_DIGEST)
    return part


def transfer_order(value):
    """Consume decode's original replay, owner and evidence slices before other objects."""
    require(type(value) is dict and type(value.get('objects')) is tuple and
        0 < len(value['objects']) <= MAX_FILES and all(ids.is_cid(cid) for cid in value['objects']) and
        len(set(value['objects'])) == len(value['objects']), D.REFUSED_BINDING)
    contained = set(value['objects'])
    require(type(value.get('evidence')) is tuple and 0 < len(value['evidence']) <= 17 and
        all(type(row) is tuple and len(row) == 2 for row in value['evidence']), D.REFUSED_BINDING)
    first = []
    for descriptor in (value.get('replay'), value.get('trained'), *(row[1] for row in value['evidence'])):
        require(type(descriptor) is dict and type(descriptor.get('parts')) is tuple and
                len(descriptor['parts']) <= MAX_FILES and
                all(ids.is_cid(cid) and cid in contained for cid in descriptor['parts']), D.REFUSED_BINDING)
        first.extend(descriptor['parts'])
    return tuple(dict.fromkeys((*first, *value['objects'])))


def _descriptor(value, limit):
    require(type(value) is dict and set(value) == {'cid', 'size', 'parts'} and
        ids.is_cid(value['cid']) and type(value['size']) is int and 0 < value['size'] <= limit and
        type(value['parts']) is tuple and
        len(value['parts']) == (value['size']+PART_BYTES-1)//PART_BYTES and
        all(ids.is_cid(cid) for cid in value['parts']), D.REFUSED_BINDING)
    return value


def _read(value, read, boundary):
    parts = []
    for index, cid in enumerate(value['parts']):
        boundary()
        raw = read(cid)
        require(type(raw) is bytes and len(raw) == min(PART_BYTES, value['size']-index*PART_BYTES) and
            ids.cid(raw) == cid, D.REFUSED_DIGEST)
        parts.append(raw)
        boundary()
    raw = b''.join(parts)
    require(len(raw) == value['size'] and ids.cid(raw) == value['cid'], D.REFUSED_DIGEST)
    boundary()
    return raw


def decode(manifest, *, read, boundary, max_input_bytes=None):
    """Full closed input grammar before a child process or device is created."""
    from mesh.runtime.fleet_native_pages import policy
    from mesh.runtime.fleet_native_recompute_factories import input_fields
    from mesh.runtime.fleet_native_contribution import MAX_PAYLOAD, MAX_RETAINED_BYTES
    require(type(manifest) is bytes and 0 < len(manifest) <= MAX_OBJECT and
        callable(read) and callable(boundary), D.REFUSED_BINDING)
    boundary()
    value = unpack(manifest)
    require(type(value) is dict and set(value) == {'v', 'kind', 'capacity_class', 'inputs',
        'trained', 'evidence', 'replay', 'objects'} and type(value['v']) is int and value['v'] == 1 and
        value['kind'] == KIND and value['capacity_class'] in ('spark-gb10-128', 'm5max-128') and
        type(value['inputs']) is dict and set(value['inputs']) == SCALARS and
        type(value['inputs']['run']) is bytes and 0 < len(value['inputs']['run']) <= S.CONTROL_BYTES,
        D.REFUSED_BINDING)
    run = S.RUN_OBJECTS.decode(value['inputs']['run'])
    _descriptor(value['trained'], policy(run)['max_state_bytes'])
    _descriptor(value['replay'], MAX_OBJECT)
    require(type(value['evidence']) is tuple and 0 < len(value['evidence']) <= 17,
        D.REFUSED_BINDING)
    total, seen = 0, set()
    for row in value['evidence']:
        require(type(row) is tuple and len(row) == 2 and type(row[0]) is tuple and len(row[0]) == 2 and
            all(type(n) is int and n >= 0 for n in row[0]) and row[0] not in seen, D.REFUSED_BINDING)
        seen.add(row[0])
        _descriptor(row[1], MAX_PAYLOAD)
        total += row[1]['size']
    require(total <= MAX_RETAINED_BYTES and type(value['objects']) is tuple and
        0 < len(value['objects']) <= MAX_FILES and all(ids.is_cid(cid) for cid in value['objects']) and
        len(set(value['objects'])) == len(value['objects']), D.REFUSED_LIMIT)
    if max_input_bytes is not None:
        require(type(max_input_bytes) is int and max_input_bytes > 0 and
            len(manifest)+value['trained']['size']+value['replay']['size']+total <= max_input_bytes,
            D.REFUSED_LIMIT, 'original fold inputs exceed the recipient budget before payload IO')
    # The small replay manifest is fully validated before reading any owner
    # or FHE bytes. Its original factory later validates the entire source.
    replay = _read(value['replay'], read, boundary)
    job = unpack(replay)
    require(S.RUN_OBJECTS.encode(input_fields(job)) == value['inputs']['run'] and
        job['capacity_class'] == value['capacity_class'] and type(job['objects']) is tuple and
        len(job['objects']) <= MAX_FILES and all(ids.is_cid(cid) for cid in job['objects']) and
        len(set(job['objects'])) == len(job['objects']), D.REFUSED_BINDING)
    expected = set(job['objects']) | set(value['replay']['parts']) | set(value['trained']['parts'])
    expected.update(cid for _, row in value['evidence'] for cid in row['parts'])
    require(expected == set(value['objects']), D.REFUSED_BINDING,
        'native fold child must receive exactly the original input closure')
    inputs = NativeFoldInputs(**value['inputs'], trained=_read(value['trained'], read, boundary),
        evidence=tuple((key, _read(row, read, boundary)) for key, row in value['evidence']))
    _, _, _, _, body = inputs.operands(boundary)
    require(job['assignment'] == inputs.assignment and
        (job['participant_id'], job['incarnation']) == (body['participant_id'], body['incarnation']) and
        (job['v'] != 3 or job['sequence'] == body['sequence']) and
        run['recompute_policy']['mode'] == 'canonical-recompute' and
        run['recompute_policy']['canonical_class'] == job['capacity_class'], D.REFUSED_BINDING)
    boundary()
    return inputs, job


def _identical(left, right):
    """Byte-for-byte operands with exact wire types, including coordinate pairs."""
    if type(left) is not type(right):
        return False
    if type(left) is tuple:
        return len(left) == len(right) and all(_identical(a, b) for a, b in zip(left, right))
    return left == right


class PackedFoldInputs:
    """One immutable serialization per relay, without source readers, budgets or authority."""
    def __init__(self):
        from mesh.runtime.fleet_native_checkpoint_source import CheckpointPartSizes
        self.lock = Lock()
        self.entry = None
        self.predecessor_sizes = CheckpointPartSizes()


class NativeFoldInputSource:
    """Ephemeral original operands; pure byte sharing never caches authority.

    ``recheck`` must retain the original elected T2/T5 source and effect. This
    low-level source is not a recipient selector or a production signer. Use
    ``NativeTrainedSet.canonical_source`` at the original effect boundary.
    """
    def __init__(self, inputs, replay_manifest, *, read, recheck, deadline, cancel=None, packed=None, external_sizes=None):
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.fleet_native_recompute_factories import input_fields
        require(type(inputs) is NativeFoldInputs and type(replay_manifest) is bytes and
            0 < len(replay_manifest) <= MAX_OBJECT and callable(read) and callable(recheck), D.REFUSED_BINDING)
        self.budget = ReadBudget(deadline, cancel)
        self.inputs, self._read, self._recheck = inputs, read, recheck
        self.external_sizes = {} if external_sizes is None else dict(external_sizes)
        require(all(ids.is_cid(cid) and type(n) is int and 0 < n <= PART_BYTES
                    for cid, n in self.external_sizes.items()), D.REFUSED_BINDING)
        self.check()
        if packed is not None:
            require(type(packed) is PackedFoldInputs, D.REFUSED_BINDING)
            with self.budget.locked(packed.lock):
                entry = packed.entry
            if entry is not None and replay_manifest == entry[1] and all(
                _identical(getattr(inputs, field.name), getattr(entry[0], field.name))
                for field in fields(NativeFoldInputs)
            ):
                self.manifest, self._parts, self._declared = entry[2:]
                self.check()
                return
        inputs.operands(self.check)
        job = unpack(replay_manifest)
        require(S.RUN_OBJECTS.encode(input_fields(job)) == inputs.run and
            job['assignment'] == inputs.assignment and type(job['objects']) is tuple and
            len(job['objects']) <= MAX_FILES and all(ids.is_cid(cid) for cid in job['objects']) and
            len(set(job['objects'])) == len(job['objects']), D.REFUSED_BINDING)
        self._parts = {}
        def describe(raw):
            parts = []
            for offset in range(0, len(raw), PART_BYTES):
                self.check()
                part = memoryview(raw)[offset:offset+PART_BYTES]
                cid = ids.cid(bytes(part))
                self._parts.setdefault(cid, part)
                parts.append(cid)
            return dict(cid=ids.cid(raw), size=len(raw), parts=tuple(parts))
        value = dict(v=1, kind=KIND, capacity_class=job['capacity_class'],
            inputs={key:getattr(inputs, key) for key in sorted(SCALARS)}, trained=describe(inputs.trained),
            evidence=tuple((key, describe(raw)) for key, raw in inputs.evidence), replay=describe(replay_manifest),
            objects=tuple(dict.fromkeys((*job['objects'],))))
        value['objects'] = tuple(dict.fromkeys((*value['objects'], *self._parts)))
        self._declared = set(value['objects'])
        self.manifest = pack(value)
        require(len(value['objects']) <= MAX_FILES and len(self.manifest) <= MAX_OBJECT, D.REFUSED_LIMIT)
        # Full original operands, replay identity and exact closure all pass
        # before the source can expose its first immutable descriptor.
        decode(self.manifest, read=self.read, boundary=self.check)
        self.check()
        # Keep no external replay objects or accepted verdict. A subsequent
        # source must independently supply byte-equal fully screened operands
        # and a fresh reader, cut, compare set and qualification.
        size = len(self.manifest)+sum(len(getattr(inputs,key)) for key in SCALARS if type(getattr(inputs,key)) is bytes)
        size += len(inputs.trained)+sum(len(raw) for _,raw in inputs.evidence)+len(replay_manifest)
        if packed is not None and size <= 8 << 20:
            self._parts = MappingProxyType(self._parts)
            self._declared = frozenset(self._declared)
            with self.budget.locked(packed.lock):
                packed.entry = (inputs,replay_manifest,self.manifest,self._parts,self._declared)

    def check(self):
        self.budget.check()
        require(type(self.inputs.original_expiry_unix_ms) is int and
            time.time_ns()//1_000_000 < self.inputs.original_expiry_unix_ms, D.REFUSED_DEADLINE)
        self._recheck()
        self.budget.check()

    def read(self, cid):
        self.check()
        require(ids.is_cid(cid) and cid in self._declared, D.REFUSED_BINDING)
        raw = bytes(self._parts[cid]) if cid in self._parts else self._read(cid)
        require(type(raw) is bytes and 0 < len(raw) <= PART_BYTES and ids.cid(raw) == cid, D.REFUSED_DIGEST)
        self.check()
        return raw

    def group(self, requested, *, manifest=False, resident=(), fill=False):
        """Return the original prefix, or fill one frame with an ordered subset of this window."""
        from mesh.wire import cbor
        self.check()
        require(type(requested) is list and 0 < len(requested) <= 32 and
            all(ids.is_cid(cid) for cid in requested) and len(set(requested)) == len(requested) and
            all(cid in self._declared for cid in requested), D.REFUSED_BINDING)
        require(all(cid in requested for cid in resident) and len(set(resident)) == len(resident)
                and not (resident and manifest), D.REFUSED_BINDING)
        result = dict(v=1, source=ids.cid(self.manifest), parts=[])
        size = 256
        if manifest:
            result['manifest'] = self.manifest
            size += len(self.manifest)
            require(size <= S.BULK_BYTES, D.REFUSED_LIMIT)
        for cid in requested:
            # Locally prepared slices already have an authenticated size.
            # Reserve the declared extent from the original export, or a full
            # fragment if this source has no authenticated size for the object.
            limit = len(self._parts[cid]) if cid in self._parts else self.external_sizes.get(cid, PART_BYTES)
            wire_size = 0 if cid in resident else limit
            if size+wire_size+128 > S.BULK_BYTES:
                if fill and result['parts']:
                    continue
                break
            raw = self.read(cid)
            if cid in self.external_sizes:
                require(len(raw) == self.external_sizes[cid], D.REFUSED_DIGEST)
            if cid in resident:
                # The elected source still rereads and hashes this exact part.
                # An authenticated recipient with the same bytes needs only its measured extent.
                result['parts'].append(dict(cid=cid, size=len(raw)))
                size += 128
            else:
                result['parts'].append(dict(cid=cid, raw=raw))
                size += len(raw)+128
        require((manifest or result['parts']) and len(cbor.encode(result)) <= S.BULK_BYTES, D.REFUSED_LIMIT)
        self.check()
        return result


def original_root(manifest, original_aggregation):
    """Resolve the original authenticated inventory at its retained physical revision."""
    if original_aggregation is None:
        return ids.cid(manifest)
    value = unpack(manifest)
    current = S.AGGREGATION_SET.decode(value['inputs']['aggregation'])
    original = S.AGGREGATION_SET.decode(original_aggregation)
    # The retained row is the actual record written by the observation CAS.
    # Validate every semantic field before reconstructing the caller's signed
    # original root. Inputs, schedule, evidence, object order and every digest
    # throughout the rest of the manifest participate in the final hash.
    require(current['source_revision'] >= original['source_revision'] and
            S.AGGREGATION_SET.encode(dict(current,source_revision=original['source_revision'])) ==
            original_aggregation, D.REFUSED_PREDECESSOR)
    return ids.cid(pack(dict(value, inputs=dict(value['inputs'],aggregation=original_aggregation))))
