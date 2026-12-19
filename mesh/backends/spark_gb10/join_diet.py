"""Fetch less when a learner restores a checkpoint it has to download (a join).

Nothing here changes what a checkpoint is, what the trusted export contains, or what the
restore compares: the restore still hands every loader the exact chunk bytes the authenticated
manifest names, and still hashes the whole resident state against that manifest afterwards.
The only thing that changes is WHERE some of those bytes come from.

Two learner-local options (mesh/participant/local_options.py), both off by default:

``join_derive_coordinator_banks``
    The checkpoint stores every expert bank twice: as the bank object (``bank_N``: all rows of
    one layer, 2-bit codes 0 -> 0, +1 -> 1, -1 -> 2, or int8 on a CPU build) and inside the
    coordinator (``offnode_code_banks[N].codes``: the rows this learner does not own, 2-bit
    codes -1 -> 0, 0 -> 1, +1 -> 2, up and down side by side per row).  The second is a fixed
    re-coding of the first.  With the option the coordinator's chunks are not fetched: the bank
    object's chunks are fetched (each checked against its sha256 as always), re-coded on the
    host, cut into chunks, and used only if every derived chunk has exactly the digest the
    manifest lists.  If a single digest differs the real chunks are fetched and the restore
    behaves as without the option.  The bank object's chunks are kept (on disk when a spill
    directory is set, otherwise in host memory) until the bank object itself loads, so they
    are fetched once.

``join_spill_dir``
    A directory for chunks that the manifest references more than once (the coordinator holds
    a copy of every runtime's and the expert optimizer's state).  A chunk with references left
    is written there after its first fetch and read back (sha256 checked) instead of being
    fetched again.  The files are removed when the restore ends.

Both apply only to a checkpoint without a local directory (a fetched one).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock, RLock

from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.fleet_formats.torch_checkpoint import REF

OPTION_DERIVE = 'join_derive_coordinator_banks'
OPTION_SPILL_DIR = 'join_spill_dir'


def options():
    """(derive banks, spill directory or '') from the installed learner-local options."""
    from mesh.participant import local_options
    return local_options.get(OPTION_DERIVE) is True, str(local_options.get(OPTION_SPILL_DIR) or '')


def _is_ref(value) -> bool:
    return type(value) is dict and set(value) == {REF}


def _digests(value):
    if _is_ref(value):
        yield from value[REF][2]
    elif type(value) is dict:
        for item in value.values():
            yield from _digests(item)
    elif type(value) in (tuple, list, set):
        for item in value:
            yield from _digests(item)


def _recode_table():
    """Byte table: four 2-bit bank codes (0, +1, -1 as 0, 1, 2) to four row codes (-1, 0, +1 as 0, 1, 2).

    The reserved field value 3 is kept as 3, so a damaged byte can never be re-coded into a valid
    one; its chunk then fails the digest comparison and the real chunk is fetched.
    """
    import numpy as np
    field = (1, 2, 0, 3)
    table = np.empty(256, dtype=np.uint8)
    for byte in range(256):
        table[byte] = sum(field[(byte >> shift) & 3] << shift for shift in (0, 2, 4, 6))
    return table


def recode_bank_bytes(packed):
    """2-bit bank bytes (numpy uint8, any shape) to the coordinator's 2-bit row bytes. Exact."""
    return _recode_table()[packed]


def pack_rows_int8(codes):
    """int8 codes in {-1, 0, 1}, shape (rows, width), to the coordinator's 2-bit row bytes.

    Same layout as the coordinator's own packer: four codes per byte along the row, lowest bits
    first, a row whose width is not a multiple of four padded with code 0.
    """
    import numpy as np
    rows, width = codes.shape
    pad = (-width) % 4
    if pad:
        codes = np.concatenate([codes, np.zeros((rows, pad), dtype=np.int8)], axis=1)
    fields = (codes + 1).astype(np.uint8).reshape(rows, -1, 4)
    return (fields[..., 0] | (fields[..., 1] << 2) | (fields[..., 2] << 4) | (fields[..., 3] << 6)).astype(np.uint8)


def derive_codes(bank, expert_ids, codes_ref):
    """The coordinator's ``codes`` tensor for ``expert_ids`` from a decoded bank object, or None.

    ``bank`` is the decoded tree of a bank object (``encoding``, ``up``, ``down``, scales);
    ``codes_ref`` is the manifest's reference for the tensor wanted (dtype, shape, digests).
    None means "this layout is not one the derivation covers"; the caller then fetches.
    """
    import numpy as np
    import torch
    dtype, shape, _chunks = codes_ref[REF]
    ids = [int(e) for e in expert_ids]
    if dtype != 'uint8' or len(shape) != 3 or shape[0] != len(ids) or shape[1] != 2 or not ids:
        return None
    width = int(shape[2])
    encoding = bank.get('encoding')
    sides = []
    for name in ('up', 'down'):
        value = bank.get(name)
        if not isinstance(value, torch.Tensor):
            return None
        array = value.detach().cpu().contiguous().numpy()
        if encoding == 'main-ternary2':
            if array.dtype != np.uint8 or width <= 0 or array.size % width:
                return None
            rows = array.reshape(-1, width)
            if max(ids) >= rows.shape[0] or min(ids) < 0:
                return None
            sides.append(recode_bank_bytes(rows[ids]))
        elif encoding == 'int8':
            if array.dtype != np.int8 or array.ndim < 2:
                return None
            rows = array.reshape(array.shape[0], -1)
            if max(ids) >= rows.shape[0] or min(ids) < 0 or (rows.shape[1] + 3) // 4 != width:
                return None
            selected = rows[ids]
            if selected.size and (selected.min() < -1 or selected.max() > 1):
                return None
            sides.append(pack_rows_int8(selected))
        else:
            return None
    return torch.from_numpy(np.ascontiguousarray(np.stack(sides, axis=1)))


class _Spill:
    """Chunks kept between two uses inside one restore: files in a private directory, or host memory."""

    def __init__(self, directory: str):
        self.directory = None
        self.memory = {}
        self.lock = Lock()
        self.bytes_now = self.bytes_peak = 0
        if directory:
            self.directory = Path(directory) / f'restore-spill-{os.getpid()}-{time.monotonic_ns()}'
            self.directory.mkdir(parents=True, exist_ok=False)

    def put(self, digest: str, raw: bytes) -> None:
        with self.lock:
            if self.directory is None:
                if digest in self.memory:
                    return
                self.memory[digest] = raw
            else:
                path = self.directory / digest
                if path.exists():
                    return
                tmp = path.with_name(digest + '.tmp')
                tmp.write_bytes(raw)
                os.replace(tmp, path)
            self.bytes_now += len(raw)
            self.bytes_peak = max(self.bytes_peak, self.bytes_now)

    def take(self, digest: str, *, last: bool):
        """The kept bytes of ``digest`` (checked again when they come from disk), or None."""
        with self.lock:
            if self.directory is None:
                raw = self.memory.pop(digest, None) if last else self.memory.get(digest)
                if raw is not None and last:
                    self.bytes_now -= len(raw)
                return raw
            path = self.directory / digest
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        ok = hashlib.sha256(raw).hexdigest() == digest
        if last or not ok:
            try:
                path.unlink()
                with self.lock:
                    self.bytes_now -= len(raw)
            except OSError:
                pass
        return raw if ok else None

    def close(self) -> None:
        self.memory.clear()
        if self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)


class DietSource:
    """Stands between the restore's reader and the checkpoint bundle; see the module text.

    ``get(digest)`` returns exactly the bytes whose sha256 is ``digest``, as the bundle would.
    """

    def __init__(self, bundle, state, *, derive: bool, spill_dir: str, tree, decode):
        self.inner = bundle
        self.directory = getattr(bundle, 'directory', None)
        self.read_small_chunks = getattr(bundle, 'read_small_chunks', None)
        self._tree, self._decode = tree, decode
        self._lock, self._derive_lock = Lock(), RLock()
        self._spill = _Spill(spill_dir)
        self._on_disk = bool(spill_dir)
        self._remaining = {}
        for digest in _digests(state):
            self._remaining[digest] = self._remaining.get(digest, 0) + 1
        # codes digest -> runtime keys whose derived rows contain it; key -> what derivation needs.
        self._plans, self._by_digest, self._bank_digests = {}, {}, set()
        self._derived, self._done = {}, {}
        banks = state.get('coordinator', {}).get('offnode_code_banks') if type(state.get('coordinator')) is dict else None
        if derive and type(banks) is dict:
            for key, entry in banks.items():
                bank_tree = state.get('bank_' + str(key))
                if (type(entry) is not dict or not _is_ref(entry.get('codes')) or type(bank_tree) is not dict
                        or not _is_ref(bank_tree.get('up')) or not _is_ref(bank_tree.get('down'))
                        or type(entry.get('expert_ids')) not in (list, tuple)):
                    continue
                self._plans[key] = (bank_tree, entry['codes'], list(entry['expert_ids']))
                for digest in entry['codes'][REF][2]:
                    self._by_digest.setdefault(digest, []).append(key)
                for side in ('up', 'down'):
                    for digest in bank_tree[side][REF][2]:
                        # The derivation reads this chunk once more than the manifest references it.
                        self._remaining[digest] = self._remaining.get(digest, 0) + 1
                        self._bank_digests.add(digest)
        self.stats = dict(fetched_bytes=0, fetched_chunks=0, derived_bytes=0, derived_chunks=0,
                          kept_bytes=0, kept_chunks=0, banks_derived=0, banks_fetched_instead=0)

    # -- plain chunks ---------------------------------------------------------------------
    def _obtain(self, digest):
        with self._lock:
            left = self._remaining.get(digest, 1) - 1
            self._remaining[digest] = left
        raw = self._spill.take(digest, last=left <= 0)
        if raw is not None:
            with self._lock:
                self.stats['kept_bytes'] += len(raw)
                self.stats['kept_chunks'] += 1
            return raw
        raw = self.inner.get(digest)
        with self._lock:
            self.stats['fetched_bytes'] += len(raw)
            self.stats['fetched_chunks'] += 1
        if left > 0 and (self._on_disk or digest in self._bank_digests):
            self._spill.put(digest, raw)
        return raw

    # -- derived chunks -------------------------------------------------------------------
    def _derive(self, key) -> None:
        bank_tree, codes_ref, expert_ids = self._plans[key]

        class _Fetch:
            get = staticmethod(self._obtain)

        ok = False
        try:
            with ThreadPoolExecutor(max_workers=4, thread_name_prefix='join-diet') as pool:
                wanted = [d for side in ('up', 'down') for d in bank_tree[side][REF][2]]
                fetched = dict(zip(wanted, pool.map(self._obtain, wanted)))

                class _Local:
                    @staticmethod
                    def get(digest, _fetched=fetched):
                        raw = _fetched.get(digest)
                        return raw if raw is not None else _Fetch.get(digest)

                bank = dict(encoding=bank_tree.get('encoding'),
                            up=self._decode(bank_tree['up'], _Local), down=self._decode(bank_tree['down'], _Local))
                del fetched
                codes = derive_codes(bank, expert_ids, codes_ref)
                del bank
                if codes is not None and tuple(codes.shape) == tuple(codes_ref[REF][1]):
                    chunks = []
                    actual = self._tree(codes, lambda digest, raw: chunks.append((digest, raw)), None, pool=pool)
                    if tuple(actual[REF]) == tuple(codes_ref[REF]):
                        for digest, raw in chunks:
                            self._derived.setdefault(digest, []).append(bytes(raw))
                        self.stats['banks_derived'] += 1
                        ok = True
        except Exception as exc:  # anything unexpected only costs the saving: the real chunks are fetched
            print(f'CHECKPOINT_JOIN_DIET_UNAVAILABLE key={key} error={type(exc).__name__}: {exc}', flush=True)
        self._done[key] = ok
        if not ok:
            self.stats['banks_fetched_instead'] += 1
            print(f'CHECKPOINT_JOIN_DIET_FETCHED_INSTEAD key={key}', flush=True)

    def get(self, digest):
        F.require(type(digest) is str and len(digest) == 64, 'invalid chunk identity')
        if digest in self._by_digest:
            with self._derive_lock:
                if not self._derived.get(digest):
                    for key in self._by_digest[digest]:
                        if key not in self._done:
                            self._derive(key)
                            if self._derived.get(digest):
                                break
                kept = self._derived.get(digest)
                if kept:
                    raw = kept.pop()
                    if not kept:
                        del self._derived[digest]
                    with self._lock:
                        self._remaining[digest] = self._remaining.get(digest, 1) - 1
                        self.stats['derived_bytes'] += len(raw)
                        self.stats['derived_chunks'] += 1
                    return raw
        return self._obtain(digest)

    def close(self) -> None:
        self._derived.clear()
        self.stats['kept_peak_bytes'] = self._spill.bytes_peak
        self._spill.close()
        print('CHECKPOINT_JOIN_DIET ' + json.dumps(self.stats, sort_keys=True), flush=True)


def source_for(bundle, state, *, tree, decode):
    """The bundle itself (base behaviour), or a DietSource when an option asks for one."""
    derive, spill_dir = options()
    if not (derive or spill_dir) or getattr(bundle, 'directory', None) is not None:
        return bundle
    return DietSource(bundle, state, derive=derive, spill_dir=spill_dir, tree=tree, decode=decode)
