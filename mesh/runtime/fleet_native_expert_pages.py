"""Signed MLX initializer inventory with bounded pages of original expert descriptors."""
from mesh.runtime.fleet_formats.tensors import pack, unpack
from mesh.runtime.fleet_native_artifacts import SLICE_BYTES, payload_size
from mesh.runtime.fleet_native_source_groups import MAX_GROUP, ExpertGroups, tensor_values
from mesh.runtime.join_control_pack import require
from mesh.wire import ids
from mesh.wire.status import DynStatus as D


def publish(writer, rows):
    pages, entries, raw = [], [], bytearray()
    for key, metadata in rows:
        encoded = pack(metadata)
        if entries and (len(entries) == MAX_GROUP or len(raw) + len(encoded) > SLICE_BYTES):
            pages.append((writer.add(bytes(raw)), tuple(entries)))
            entries, raw = [], bytearray()
        entries.append((key, ids.cid(encoded), len(encoded)))
        raw.extend(encoded)
    if entries:
        pages.append((writer.add(bytes(raw)), tuple(entries)))
    return writer.value(dict(v=2, pages=tuple(pages)))


def open_rows(artifacts, reader, inventory, identities):
    require(type(inventory) is dict, D.REFUSED_BINDING)
    if 'v' not in inventory:
        require(set(inventory) == set(identities) and
                all(ids.is_cid(cid) and cid in artifacts.value['payloads'] for cid in inventory.values()),
                D.REFUSED_BINDING)
        return ExpertGroups(artifacts, reader, inventory)
    return ExpertPages(artifacts, reader, inventory, identities)


class ExpertPages:
    def __init__(self, artifacts, reader, inventory, identities):
        self.artifacts, self.reader = artifacts, reader
        require(set(inventory) == {'v', 'pages'} and type(inventory['v']) is int and inventory['v'] == 2
                and type(inventory['pages']) is tuple and 0 < len(inventory['pages']) <= len(identities),
                D.REFUSED_BINDING)
        self.pages = {}
        for page in inventory['pages']:
            require(type(page) is tuple and len(page) == 2, D.REFUSED_BINDING)
            cid, entries = page
            require(ids.is_cid(cid) and cid in artifacts.value['payloads'] and type(entries) is tuple
                    and 0 < len(entries) <= MAX_GROUP, D.REFUSED_BINDING)
            size = 0
            for entry in entries:
                require(type(entry) is tuple and len(entry) == 3, D.REFUSED_BINDING)
                key, digest, extent = entry
                require(type(key) is tuple and len(key) == 2 and all(type(n) is int for n in key)
                        and key in identities and key not in self.pages and ids.is_cid(digest)
                        and type(extent) is int and extent > 0, D.REFUSED_BINDING)
                self.pages[key] = page
                size += extent
            require(size == payload_size(artifacts.value, cid) and (len(entries) == 1 or size <= SLICE_BYTES),
                    D.REFUSED_LIMIT)
        require(self.pages.keys() == identities.keys(), D.REFUSED_BINDING)
        self.rows, self.values = {}, None

    def row(self, key):
        from mesh.runtime.fleet_native_recompute_factories import InputArtifacts
        if type(self.artifacts) is InputArtifacts:
            self.artifacts.boundary()
        elif hasattr(self.artifacts, 'client'):
            require(not self.artifacts.client.endpoint.cancel.is_set(), D.REVOKED)
        if key not in self.rows:
            cid, entries = self.pages[key]
            raw = self.artifacts.read(cid)
            require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
            rows, offset = {}, 0
            for coordinate, digest, extent in entries:
                encoded = raw[offset:offset + extent]
                require(len(encoded) == extent and ids.cid(encoded) == digest, D.REFUSED_DIGEST)
                rows[coordinate] = unpack(encoded)
                offset += extent
            require(offset == len(raw), D.REFUSED_DIGEST)
            values = tensor_values(self.reader, rows) if callable(getattr(self.artifacts, 'read_many', None)) else None
            self.rows, self.values = rows, values
        return self.rows[key], self.values
