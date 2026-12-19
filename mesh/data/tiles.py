"""B3.7/B3.9.1 sealed corpus and tile placement, using the common wire profile."""
from __future__ import annotations

import hashlib
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from mesh.control import schema as S
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def require(ok, status=D.RECORD_REJECTED, message=''):
    if not ok:
        raise DynError(status, message)


TILE = S.Schema('corpus-tile', (
    S.F('v', S.UINT),
    S.F('tile_index', S.UINT), S.F('cid', S.CID), S.F('token_count', S.UINT),
    S.F('part_count', S.UINT), S.F('part_tokens', S.ARRAY, elem=S.UINT),
))
MANIFEST = S.Schema('corpus-manifest', (
    S.F('v', S.UINT), S.F('run_genesis_id', S.HEX32), S.F('run_id', S.HEX32),
    S.F('lineage_id', S.HEX32), S.F('merkle_root', S.DIGEST),
    S.F('tiles', S.ARRAY, elem=S.MAP),
))
MEMBER_TABLE = S.Schema('corpus-member-table', (
    S.F('v', S.UINT), S.F('run_genesis_id', S.HEX32), S.F('run_id', S.HEX32),
    S.F('lineage_id', S.HEX32), S.F('corpus_manifest_cid', S.CID),
    S.F('members', S.ARRAY, elem=S.MAP),
))
MEMBER = S.Schema('corpus-member', (
    S.F('v', S.UINT), S.F('name', S.TSTR), S.F('n_tokens', S.UINT),
    S.F('tile_start', S.UINT), S.F('tile_end', S.UINT),
))
TILE_RECORD = S.Schema('tile', (
    S.F('v', S.UINT), S.F('cid', S.CID), S.F('epoch', S.UINT),
    S.F('replicas', S.ARRAY, elem=S.PEER_ID),
    S.F('failure_domains', S.ARRAY, elem=S.TSTR),
    S.F('primary', S.PEER_ID, required=False), S.F('degraded', S.BOOL),
    S.F('single_copy', S.BOOL), S.F('loss_incident_id', S.HEX32, required=False),
))


class CorpusManifest:
    def __init__(self, signed: bytes, resolver):
        verified = envelope.verify('corpus-manifest', signed, resolver)
        self.signer_key_id = verified.signer_key_id
        self.body = MANIFEST.validate(verified.body)
        self.signed, self.cid = signed, ids.cid(signed)
        tiles = self.body['tiles']
        require(bool(tiles), message='empty corpus')
        require(self.body['merkle_root'] == ids.sha256(cbor.encode(tiles)), D.REFUSED_DIGEST)
        for i, tile in enumerate(tiles):
            require('v' not in tile)
            TILE.validate(dict(v=1, **tile))
            require(tile['tile_index'] == i and tile['part_count'] == len(tile['part_tokens'])
                    and tile['part_count'] > 0 and all(n > 0 for n in tile['part_tokens'])
                    and sum(tile['part_tokens']) == tile['token_count'], message='sealed tile layout')

    def tile(self, visit: int) -> dict:
        # [DECISION] Cursor indices are absolute tile visits; a corpus cover
        # resolves content modulo the sealed manifest length. Never reuse a visit.
        require(type(visit) is int and visit >= 0)
        return self.body['tiles'][visit % len(self.body['tiles'])]

    def parts(self, interval: dict) -> list[dict]:
        require(isinstance(interval, dict) and set(interval) in (
            {'tile_start', 'tile_end'}, {'tile_start', 'tile_end', 'start_part', 'end_part'}))
        start, end = interval['tile_start'], interval['tile_end']
        require(type(start) is int and type(end) is int and 0 <= start < end)
        partial = 'start_part' in interval
        if partial:
            a, b = interval['start_part'], interval['end_part']
            require(type(a) is int and type(b) is int and 0 <= a < self.tile(start)['part_count']
                    and 0 < b <= self.tile(end - 1)['part_count'] and (end > start + 1 or a < b))
        result = []
        for visit in range(start, end):
            tile = self.tile(visit)
            lo = interval['start_part'] if partial and visit == start else 0
            hi = interval['end_part'] if partial and visit == end - 1 else tile['part_count']
            result.extend(dict(tile_index=visit, tile_part=p, tokens=tile['part_tokens'][p])
                          for p in range(lo, hi))
        return result


class CorpusMemberTable:
    """B3.9.7 signed raw member coordinates, bound before serving data."""
    def __init__(self, signed: bytes, resolver):
        require(signed is not None, D.REFUSED_BINDING, 'missing corpus member table')
        verified = envelope.verify('corpus-member-table', signed, resolver)
        self.body = self._validate_body(verified.body)
        self.signed, self.cid = signed, ids.cid(signed)
        self.signer_key_id = verified.signer_key_id

    @staticmethod
    def _validate_body(body):
        try:
            MEMBER_TABLE.validate(body)
            for member in body['members']:
                require('v' not in member, D.UNKNOWN_FIELD)
                MEMBER.validate(dict(v=1, **member))
                require(member['n_tokens'] > 0, message='empty member')
        except DynError as exc:
            # B3.9.7 explicitly assigns malformed bodies RECORD_REJECTED or
            # UNKNOWN_FIELD, including otherwise generic schema missing fields.
            if exc.status == D.MISSING_FIELD:
                raise DynError(D.RECORD_REJECTED, str(exc)) from None
            raise
        return body

    @staticmethod
    def _validate_layout(body, manifest, *, seq_len):
        CorpusMemberTable._validate_body(body)
        members, tiles = body['members'], manifest.body['tiles']
        require(bool(members), D.REFUSED_BINDING, 'missing members')
        cursor, seen = 0, set()
        if seq_len is not None:
            require(type(seq_len) is int and seq_len > 0, D.REFUSED_BINDING)
        for member in members:
            start, end = member['tile_start'], member['tile_end']
            require(member['name'] not in seen and start == cursor and start < end <= len(tiles)
                    and member['n_tokens'] == sum(t['token_count'] for t in tiles[start:end]),
                    D.REFUSED_BINDING, 'member partition or raw length')
            if seq_len is not None:
                require(all(t['token_count'] % seq_len == 0 for t in tiles[start:end]),
                        D.REFUSED_BINDING, 'unaligned member tile')
            seen.add(member['name'])
            cursor = end
        require(cursor == len(tiles), D.REFUSED_BINDING, 'unsealed tiles')

    def bind(self, manifest: CorpusManifest, run_object: dict, *, seq_len=None):
        require(self.signer_key_id == manifest.signer_key_id, D.CERT_INVALID,
                'member table signer differs from manifest signer')
        require(S.binding_of(self.body) == S.binding_of(manifest.body) == S.binding_of(run_object)
                and self.body['corpus_manifest_cid'] == manifest.cid
                and run_object.get('corpus_manifest_cid') == manifest.cid, D.REFUSED_BINDING)
        self._validate_layout(self.body, manifest, seq_len=seq_len)
        tiles = manifest.body['tiles']
        self._file_layout = tuple(
            (member['name'], member['n_tokens'], tuple(
                (tiles[index]['cid'], tiles[index]['token_count'])
                for index in range(member['tile_start'], member['tile_end'])))
            for member in self.body['members'])

    def validate_files(self, members):
        """Exact raw LE-u32 bytes, not only the file length or a virtual sample count.

        The returned CID of each member is the hash of this same read. Callers
        must not reopen the path to name the bytes the seal just verified.
        """
        require(getattr(self, '_file_layout', None) is not None, D.REFUSED_BINDING, 'member table is not bound')
        require(len(members) == len(self.body['members']) == len(self._file_layout), D.REFUSED_BINDING)
        verified = []
        for local, sealed, layout in zip(members, self.body['members'], self._file_layout):
            name, n_tokens, tiles = layout
            path = Path(local.path)
            require(local.name == sealed['name'] == name and local.n_tokens == sealed['n_tokens'] == n_tokens
                    and path.stat().st_size == n_tokens * 4,
                    D.REFUSED_BINDING, 'local member differs from seal')
            digest = hashlib.sha256()
            with path.open('rb') as handle:
                for cid, count in tiles:
                    raw = handle.read(count * 4)
                    require(len(raw) == count * 4 and ids.cid(raw) == cid,
                            D.REFUSED_BINDING, 'local member bytes differ from seal')
                    digest.update(raw)
                require(not handle.read(1), D.REFUSED_BINDING, 'local member bytes differ from seal')
            verified.append(ids.CID_PREFIX + digest.digest())
        return tuple(verified)

    def next_tile(self, visit, manifest):
        """C-RC2-26 lookahead, None means the final target must be masked."""
        self.bind(manifest, dict(manifest.body, corpus_manifest_cid=manifest.cid))
        manifest.tile(visit)  # Validate the absolute visit.
        index = visit % len(manifest.body['tiles'])
        member = next(m for m in self.body['members'] if m['tile_start'] <= index < m['tile_end'])
        return visit+1 if index+1 < member['tile_end'] else None


@dataclass(frozen=True)
class CorpusMember:
    name: str
    path: Path
    n_tokens: int


class NasInventory:
    """Pinned NAS-local locations for the ORIGINAL signed corpus, without copies.

    This is deployment metadata, not another signed corpus format. Its SHA256
    must be pinned independently by the operator. Manifest/table signatures and
    the RunObject remain authoritative. Only NAS processes receive these paths.
    """
    def __init__(self, raw, *, digest, root, manifest, member_table, run_object):
        import os
        import stat
        require(type(digest) is bytes and len(digest) == 32 and ids.sha256(raw) == digest,
                D.REFUSED_DIGEST, 'NAS inventory pin')
        body = cbor.decode(raw)
        require(type(body) is dict and set(body) == {
            'v', 'corpus', 'revision', 'manifest_cid', 'member_table_cid', 'members'}
            and type(body['v']) is int and body['v'] == 1 and body['corpus'] == 'MT-1'
            and type(body['revision']) is int and body['revision'] == 7,
            D.REFUSED_BINDING, 'MT-1 r7 inventory required')
        member_table.bind(manifest, run_object, seq_len=run_object.get('model', {}).get('sequence_length'))
        require(body['manifest_cid'] == manifest.cid and body['member_table_cid'] == member_table.cid,
                D.REFUSED_BINDING, 'NAS signed corpus identity')
        require(type(body['members']) is list and len(body['members']) == len(member_table.body['members']),
                D.REFUSED_BINDING, 'NAS member inventory')
        require(all(0 < t['token_count'] * 4 <= S.BULK_BYTES for t in manifest.body['tiles']),
                D.REFUSED_LIMIT, 'NAS tile exceeds existing bulk cap')
        self.root = Path(root)
        require(self.root.is_absolute() and '..' not in self.root.parts, D.REFUSED_BINDING, 'absolute NAS root')
        self.manifest, self.table = manifest, member_table
        self.members, self.locations = {}, {}
        for row, sealed in zip(body['members'], member_table.body['members']):
            require(type(row) is dict and set(row) == {'name', 'path', 'n_tokens', 'sha256'}
                    and row['name'] == sealed['name'] and row['n_tokens'] == sealed['n_tokens']
                    and type(row['sha256']) is bytes and len(row['sha256']) == 32,
                    D.REFUSED_BINDING, 'NAS member differs from signed table')
            path = row['path']
            require(type(path) is str and bool(path) and not path.startswith('/')
                    and all(p not in ('', '.', '..') for p in path.split('/')),
                    D.REFUSED_BINDING, 'NAS path must stay beneath read-only root')
            self.members[row['name']] = dict(row)
            offset = 0
            for index in range(sealed['tile_start'], sealed['tile_end']):
                tile = manifest.body['tiles'][index]
                self.locations[index] = (row['name'], offset, dict(tile))
                offset += tile['token_count'] * 4
        # Verify root without resolving any symlink. Child opens use openat.
        fd = self._open_root()
        try:
            require(stat.S_ISDIR(os.fstat(fd).st_mode), D.REFUSED_BINDING)
        finally:
            os.close(fd)

    def _open_root(self):
        import os
        fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
        try:
            for part in self.root.parts[1:]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = child
            return fd
        except BaseException:
            os.close(fd)
            raise

    def _open(self, member):
        import os
        import stat
        row = self.members[member]
        fd = self._open_root()
        try:
            components = row['path'].split('/')
            for component in components[:-1]:
                child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = child
            child = os.open(components[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            try:
                info = os.fstat(child)
                require(stat.S_ISREG(info.st_mode) and info.st_size == row['n_tokens'] * 4,
                        D.REFUSED_BINDING, 'NAS member type/length')
                return os.fdopen(child, 'rb')
            except BaseException:
                os.close(child)
                raise
        finally:
            os.close(fd)

    def read_tile(self, member, tile_index, cid, token_count):
        import os
        require(type(tile_index) is int and tile_index in self.locations, D.REFUSED_BINDING, 'NAS tile index')
        name, offset, tile = self.locations[tile_index]
        require(member == name and cid == tile['cid'] and type(token_count) is int
                and token_count == tile['token_count'],
                D.REFUSED_BINDING, 'NAS member/tile/range differs')
        with self._open(member) as handle:
            before = os.fstat(handle.fileno())
            handle.seek(offset)
            raw = handle.read(token_count * 4)
            after = os.fstat(handle.fileno())
            require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                    == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
                    D.REFUSED_DIGEST, 'NAS member changed during read')
        return verify_le_u32_tile(tile, raw, vocab=201216)

    def verify_members(self):
        """Full tile and member hash census, NAS-local; no tile files are made."""
        result = []
        for sealed in self.table.body['members']:
            digest = hashlib.sha256()
            with self._open(sealed['name']) as handle:
                for index in range(sealed['tile_start'], sealed['tile_end']):
                    tile = self.manifest.body['tiles'][index]
                    raw = handle.read(tile['token_count'] * 4)
                    verify_le_u32_tile(tile, raw, vocab=201216)
                    digest.update(raw)
                require(not handle.read(1), D.REFUSED_DIGEST, 'NAS member grew')
            require(digest.digest() == self.members[sealed['name']]['sha256'],
                    D.REFUSED_DIGEST, 'NAS member digest')
            result.append(dict(name=sealed['name'], n_tokens=sealed['n_tokens'], sha256=digest.digest()))
        return result


@dataclass(frozen=True)
class SealedCorpus:
    manifest: CorpusManifest
    member_table: CorpusMemberTable
    tile_paths: dict


class UnsignedCorpus:
    """Offline signing inputs. No envelope exists yet, so this has no CID.

    Sign manifest_body first, verify the returned envelope as CorpusManifest,
    then call member_table_body(manifest) for the second signing request.
    member_entries alone are not a corpus-member-table wire body.

    Returned maps and lists are thawed copies. Mutating them does not alias the
    prepared corpus. tile_paths cannot be rebound.
    """
    def __init__(self, manifest_body, member_entries, tile_paths, seq_len):
        self._manifest_body = deepcopy(manifest_body)
        self._member_entries = deepcopy(member_entries)
        self._tile_paths = MappingProxyType({cid: Path(path) for cid, path in tile_paths.items()})
        self._seq_len = seq_len

    @property
    def manifest_body(self):
        return deepcopy(self._manifest_body)

    @property
    def member_entries(self):
        return deepcopy(self._member_entries)

    @property
    def tile_paths(self):
        return self._tile_paths

    @property
    def seq_len(self):
        return self._seq_len

    def with_tile_paths(self, tile_paths):
        return UnsignedCorpus(self._manifest_body, self._member_entries, tile_paths, self._seq_len)

    def member_table_body(self, manifest: CorpusManifest) -> dict:
        manifest_body = self.manifest_body
        members = self.member_entries
        require(isinstance(manifest, CorpusManifest)
                and manifest.body == manifest_body
                and manifest.cid == ids.cid(manifest.signed)
                and manifest.body == envelope.open_envelope(manifest.signed)['_body'],
                D.REFUSED_BINDING, 'signed manifest differs from prepared body')
        body = MEMBER_TABLE.validate(dict(
            v=1, **S.binding_of(manifest_body),
            corpus_manifest_cid=manifest.cid, members=members))
        CorpusMemberTable._validate_layout(body, manifest, seq_len=self._seq_len)
        return body


def seal_corpus(members, binding: dict, *, seq_len: int, tile_tokens: int,
                part_tokens: int, seed: bytes | None = None, output_dir) -> SealedCorpus | UnsignedCorpus:
    """Stream raw LE-u32 members for offline signing, or emit signed documents.

    [DECISION] Refuse non-sequence-sized tails rather than pad or drop raw tokens.
    Input sizes are explicit, so a stale declaration cannot silently change a seal.
    Tiles are streamed to disk; memory is bounded by tile_tokens * 4 bytes.
    seed=None returns unsigned manifest/member inputs without using any key;
    a signed envelope's CID is required before preparing the member-table body.
    """
    members = list(members)
    require(all(type(n) is int and n > 0 for n in (seq_len, tile_tokens, part_tokens))
            and tile_tokens % seq_len == part_tokens % seq_len == 0, D.REFUSED_BINDING)
    require(bool(members) and len({m.name for m in members}) == len(members), D.REFUSED_BINDING)
    for member in members:
        require(isinstance(member.name, str) and type(member.n_tokens) is int and member.n_tokens > 0
                and member.n_tokens % seq_len == 0
                and Path(member.path).stat().st_size == member.n_tokens * 4,
                D.REFUSED_BINDING, 'raw member size or alignment')
    target = Path(output_dir)
    (target/'tiles').mkdir(parents=True, exist_ok=True)
    tiles, entries, paths, digests = [], [], {}, []
    chunk = tile_tokens * 4
    for member in members:
        start = len(tiles)
        digest = hashlib.sha256()
        with Path(member.path).open('rb') as source:
            remaining = member.n_tokens
            while remaining:
                count = min(tile_tokens, remaining)
                raw = source.read(count * 4)
                require(len(raw) == count * 4, D.REFUSED_BINDING, 'member truncated during seal')
                digest.update(raw)
                cid = ids.cid(raw)  # C-RC2-26: exactly the original LE-u32 bytes.
                path = target/'tiles'/f'{cid.hex()}.bin'
                path.write_bytes(raw)
                paths[cid] = path
                parts = [min(part_tokens, count-i) for i in range(0, count, part_tokens)]
                tiles.append(dict(tile_index=len(tiles), cid=cid, token_count=count,
                                  part_count=len(parts), part_tokens=parts))
                remaining -= count
            require(not source.read(1), D.REFUSED_BINDING, 'member grew during seal')
        entries.append(dict(name=member.name, n_tokens=member.n_tokens,
                            tile_start=start, tile_end=len(tiles)))
        digests.append(digest.digest())
    body = MANIFEST.validate(dict(v=1, **S.binding_of(binding), tiles=tiles,
                                  merkle_root=ids.sha256(cbor.encode(tiles))))
    # Recheck every input after streaming, including a same-length replacement.
    for member, want in zip(members, digests):
        check = hashlib.sha256()
        remaining = member.n_tokens * 4
        with Path(member.path).open('rb') as source:
            while remaining:
                raw = source.read(min(chunk, remaining))
                require(len(raw) == min(chunk, remaining), D.REFUSED_BINDING, 'raw member changed during seal')
                check.update(raw)
                remaining -= len(raw)
            require(not source.read(1), D.REFUSED_BINDING, 'raw member changed during seal')
        require(check.digest() == want, D.REFUSED_BINDING, 'raw member changed during seal')
    for cid, path in paths.items():
        require(_file_cid(path) == cid, D.REFUSED_BINDING, 'tile changed during seal')
    unsigned = UnsignedCorpus(body, entries, paths, seq_len)
    if seed is None:
        return unsigned
    pubkey = envelope.pubkey_of_seed(seed)
    manifest = CorpusManifest(envelope.sign('corpus-manifest', body, seed), pubkey)
    # B3.9.7: validate the table against its manifest BEFORE signing it.
    body = unsigned.member_table_body(manifest)
    table = CorpusMemberTable(envelope.sign('corpus-member-table', body, seed), pubkey)
    table.bind(manifest, dict(binding, corpus_manifest_cid=manifest.cid), seq_len=seq_len)
    table.validate_files(members)
    (target/'corpus-manifest.cbor').write_bytes(manifest.signed)
    (target/'corpus-member-table.cbor').write_bytes(table.signed)
    return SealedCorpus(manifest, table, paths)


def verify_le_u32_tile(tile: dict, raw, *, vocab: int) -> bytes:
    """C-RC2-26: one sealed tile is exactly token_count little-endian u32 ids.

    The CID is over those bytes. A short buffer, a swapped tile, or an id
    outside the frozen vocabulary is refused before any training sample is cut.
    """
    import struct
    require(isinstance(raw, (bytes, bytearray, memoryview)), D.REFUSED_DIGEST, 'tile payload')
    raw = bytes(raw)
    count = tile.get('token_count')
    require(type(count) is int and count > 0 and type(vocab) is int and vocab > 0, D.REFUSED_BINDING, 'tile token_count')
    if len(raw) != count * 4:
        require(False, D.REFUSED_DIGEST, 'truncated tile' if len(raw) < count * 4 else 'tile length')
    require(tile.get('cid') == ids.cid(raw), D.REFUSED_DIGEST, 'tile digest')
    for (token,) in struct.iter_unpack('<I', raw):
        require(token < vocab, D.REFUSED_BINDING, 'token outside vocab')
    return raw


def _file_cid(path: Path) -> bytes:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while True:
            raw = handle.read(1024 * 1024)
            if not raw:
                return ids.CID_PREFIX + digest.digest()
            digest.update(raw)


def _tokenizer_cid() -> bytes:
    from mesh.data.fleet_stream import PRODUCTION_TOKENIZER, PRODUCTION_VOCAB
    return ids.cid(cbor.encode({
        'v': 1, 'tokenizer_id': PRODUCTION_TOKENIZER, 'vocab': PRODUCTION_VOCAB,
    }))


def author_document_source(binding, *, manifest, member_table, members, documents,
                           source_generation, source_revision, dependencies):
    """Accepted document boundaries. Lengths come from raw members, never a batch.

    A short tail is a document whose token_count is not a multiple of the
    training sequence. Tile alignment stays on the sealed corpus.
    """
    require(type(source_generation) is int and source_generation > 0, D.REFUSED_BINDING, 'source generation')
    require(type(source_revision) is int and source_revision > 0, D.REFUSED_BINDING, 'source revision')
    require(isinstance(manifest, CorpusManifest) and isinstance(member_table, CorpusMemberTable),
            D.REFUSED_BINDING, 'accepted corpus documents required')
    member_table.bind(manifest, dict(binding, corpus_manifest_cid=manifest.cid))
    require(len(members) == len(member_table.body['members']), D.REFUSED_BINDING, 'member inventory')
    # One read verifies every sealed tile and names that occurrence. A later
    # open of the same path is not the signed member.
    verified = member_table.validate_files(members)
    spans, total = [], 0
    for cid, sealed in zip(verified, member_table.body['members']):
        count = sealed['n_tokens']
        spans.append((total, total + count, cid))
        total += count
    for row in documents:
        require(isinstance(row, dict), D.REFUSED_BINDING, 'document member is not an accepted raw member')
        cid, start, count = row.get('member_cid'), row.get('token_start'), row.get('token_count')
        require(type(start) is int and start >= 0 and type(count) is int and count > 0,
                D.REFUSED_BINDING, 'document length')
        end = start + count
        require(any(span_start <= start and end <= span_end and cid == span_cid
                    for span_start, span_end, span_cid in spans),
                D.REFUSED_BINDING, 'document interval leaves its sealed member')
    value = dict(
        v=2, **S.binding_of(binding), manifest_cid=manifest.cid, member_table_cid=member_table.cid,
        tokenizer_cid=_tokenizer_cid(), total_tokens=total, documents=list(documents),
        source_generation=source_generation, source_revision=source_revision, dependencies=dependencies)
    return S.validate_document_source(value)


class TileRecord:
    def __init__(self, body: dict, *, single_region=False):
        self.body = TILE_RECORD.validate(body)
        r, domains = body['replicas'], body['failure_domains']
        require(len(r) == len(domains) and len(r) <= 3 and len(set(r)) == len(r))
        require(body['degraded'] == (len(r) == 1) and body['single_copy'] == (len(r) == 1))
        require((body.get('primary') in r and 'loss_incident_id' not in body) if r
                else ('primary' not in body and 'loss_incident_id' in body))
        if len(r) >= 2 and not body['degraded'] and not single_region:
            require(len(set(domains)) == len(domains), D.DIVERSITY_UNMET)


class CorpusView:
    """Trainer content/member view; the injected lookup reads committed placement."""
    def __init__(self, manifest: CorpusManifest, placement, fetch):
        self.manifest, self.placement, self.fetch = manifest, placement, fetch

    def member_tiles(self):
        return [dict(tile) for tile in self.manifest.body['tiles']]

    def read(self, visit, *, start=0, end=None):
        tile = self.manifest.tile(visit)
        record = self.placement(tile['cid'])
        require(isinstance(record, TileRecord) and record.body['cid'] == tile['cid'])
        require(bool(record.body['replicas']), D.REFUSED_STATE, 'quarantined tile')
        # [DECISION] Verify the complete immutable tile before exposing a byte
        # range. A transport without Merkle range proofs cannot verify a slice.
        last = None
        for peer in record.body['replicas']:
            try:
                raw = self.fetch(peer, tile['cid'])
                require(ids.cid(raw) == tile['cid'], D.REFUSED_DIGEST)
                require(type(start) is int and 0 <= start <= len(raw)
                        and (end is None or type(end) is int and start <= end <= len(raw)))
                return raw[start:end]
            except (OSError, DynError) as exc:
                last = exc
        if isinstance(last, DynError):
            raise last
        raise DynError(D.RETRY_UNAVAILABLE, str(last))

    @classmethod
    def from_store(cls, manifest, store, partition, fetch, *, single_region=False):
        require(partition.domain == 'placement')
        def lookup(cid):
            rows, _ = store.get_many([partition.key('lineage'), partition.key(S.rest('tile', cid))])
            line = rows[partition.key('lineage')]
            row = rows[partition.key(S.rest('tile', cid))]
            require(line is not None and S.LINEAGE_BINDING.decode(line.value) ==
                    dict(v=1, **S.binding_of(manifest.body)), D.WRONG_RUN)
            require(row is not None, D.REFUSED_STATE)
            return TileRecord(cbor.decode(row.value), single_region=single_region)
        return cls(manifest, lookup, fetch)


def placement_genesis_rows(records, *, single_region=False):
    """Validated B3.7 rows for placement/0's T-57 bootstrap, owned by composer."""
    result, seen = [], set()
    for body in records:
        tile = TileRecord(body, single_region=single_region)
        require(tile.body['cid'] not in seen, message='duplicate tile placement')
        seen.add(tile.body['cid'])
        result.append((S.rest('tile', tile.body['cid']), TILE_RECORD.encode(tile.body)))
    return result
