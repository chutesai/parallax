"""An owner slot's large per-expert state in mapped files instead of process memory.

A slot worker holds, for every expert of its slot, the expert's master (single precision,
4 bytes a parameter: the fold's real state) and its codes (one byte a code as the kit reads
them).  At launch shape that is 139 MiB an expert, 2.7 GiB for a slot of 20 experts, held in
the process whether or not the expert is being folded.  A fold touches ONE expert.

``MappedBank`` gives the worker the same tensors backed by files under its work directory
(shared mappings): the kit reads and writes them exactly as before (the same tensor objects,
the same in-place operations, so every fold result is the same bytes), and after a fold the
worker hands the pages back (``release``).  What stays in the process between folds is then
the small per-expert state (adapter factors, anchors, moments); the masters and codes of an
expert that is not being folded are on disk, and the kernel's page cache keeps what fits.

The third holder grows with the FLEET, not with the slot: for every expert the kit keeps the
last row each contributor sent (the row its next one is taken against), up to 256 contributors
an expert, 1.1 MiB a row at launch shape: 288 MiB an expert once 256 learners have reached it,
540 GiB for 1,920 experts.  ``MappedRows`` is that table (the kit's ordered mapping, the same
order, the same rows) with every row in a mapped file.

Releasing is always safe: a page of a shared file mapping that is released is not lost, it
is read again from the file (or the page cache) when it is next touched, and a changed page
is written to the file by the kernel.  The files are scratch: they are made again from the
slot's checkpoint and journal (or its genesis) at every start; durability is the journal's
and the checkpoint store's, as before.
"""
from __future__ import annotations

import collections
import ctypes
import ctypes.util
import mmap
import os
import shutil
import sys
from pathlib import Path
from typing import Any

MADV_DONTNEED = 4
# A row's place in its file is a multiple of this many bytes (a whole number of pages on every
# host this runs on: 4 KiB, 16 KiB and 64 KiB pages).
_ROW_ALIGN = 65536

_libc = None


def _madvise(addr: int, length: int, advice: int) -> int:
    global _libc
    if _libc is None:
        _libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
        _libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _libc.madvise.restype = ctypes.c_int
    return int(_libc.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(length), ctypes.c_int(advice)))


class MappedMasters(dict):
    """The kit's ``masters_up`` / ``masters_dn`` table (local expert id -> master) with every
    master in a mapped file.  An assignment copies the values into the expert's mapped tensor
    (the kit mostly changes a master in place; where it assigns a new tensor the values are
    taken and the mapping stays).  A value of another shape or type is kept as given."""

    def __init__(self, bank: "MappedBank", name: str, shape: tuple[int, int]) -> None:
        super().__init__()
        self._bank = bank
        self._name = name
        self._shape = tuple(int(x) for x in shape)

    def __setitem__(self, key, value) -> None:
        import torch

        current = dict.get(self, key)
        if (
            isinstance(value, torch.Tensor) and value.dtype == torch.float32 and value.device.type == "cpu"
            and tuple(value.shape) == self._shape and not value.requires_grad
        ):
            if current is None or not self._bank.owns(current):
                current = self._bank.tensor(f"{self._name}.{int(key)}", self._shape, torch.float32)
                dict.__setitem__(self, key, current)
            if current is not value:
                current.copy_(value)
            return
        dict.__setitem__(self, key, value)


class MappedRows(collections.OrderedDict):
    """The kit's table of one expert's contributor rows (contributor id -> its last row, oldest
    first) with the rows in one mapped file.  A row that is stored is copied into a place of the
    file that no live row occupies, and the entry is a tensor over that place; a row that is
    replaced or forgotten gives its place back.  The kit reads a stored row and never changes it,
    so an entry holds the values it was given until it is replaced, as before.  A value that is
    not a row of this table's width and type, or a row beyond the file's places, is kept as given."""

    def __init__(self, bank: "MappedBank", name: str, width: int, dtype, places: int) -> None:
        super().__init__()
        self._bank = bank
        self._name = name
        self._width = int(width)
        self._dtype = dtype
        self._places = int(places)
        self._place_of: dict[Any, int] = {}
        self._free: list[int] = []
        self._next = 0

    def _take(self) -> int | None:
        if self._free:
            return self._free.pop()
        if self._next < self._places:
            self._next += 1
            return self._next - 1
        return None

    def _give_back(self, key) -> None:
        place = self._place_of.pop(key, None)
        if place is not None:
            self._bank.drop_row(self._name, place)
            self._free.append(place)

    def __setitem__(self, key, value) -> None:
        import torch

        if (
            isinstance(value, torch.Tensor) and value.dtype == self._dtype and value.device.type == "cpu"
            and value.ndim == 1 and int(value.numel()) == self._width and not value.requires_grad
            and not self._bank.owns(value)
        ):
            place = self._take()
            if place is not None:
                row = self._bank.row(self._name, place, self._width, self._dtype, self._places)
                row.copy_(value)
                # the new place is written before the old one is given back: a reader of the old
                # entry (none is known) would still see its values until the next row is stored
                self._give_back(key)
                self._place_of[key] = place
                super().__setitem__(key, row)
                return
        self._give_back(key)
        super().__setitem__(key, value)

    def __delitem__(self, key) -> None:
        super().__delitem__(key)
        self._give_back(key)

    def pop(self, key, *default):
        if key in self:
            value = super().pop(key)
            self._give_back(key)
            return value
        if default:
            return default[0]
        raise KeyError(key)

    def popitem(self, last: bool = True):
        key, value = super().popitem(last=last)
        self._give_back(key)
        return key, value

    def clear(self) -> None:
        for key in list(self._place_of):
            self._give_back(key)
        super().clear()

    def rows_in_process_memory(self) -> int:
        """Bytes of this table's rows that are NOT in the mapped file (kept as given)."""
        return sum(int(v.numel()) * int(v.element_size()) for k, v in self.items()
                   if k not in self._place_of and hasattr(v, "numel"))


class MappedBank:
    """Tensors backed by files in ``directory`` (removed and made again at construction)."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        if self.directory.exists():
            shutil.rmtree(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._maps: dict[str, tuple[Any, int, int]] = {}    # name -> (tensor, address, bytes)
        self._owned: set[int] = set()                         # data pointers of the mapped tensors
        self._row_files: dict[str, tuple[Any, int]] = {}     # table name -> (the table's one mapping, bytes a place)
        self._row_maps: dict[tuple[str, int], tuple[Any, Any, int, int]] = {}   # (table, place) -> (tensor, mapping, address, bytes)
        self.releases = 0
        self.release_errors = 0

    def tensor(self, name: str, shape, dtype):
        """A zero tensor of ``shape`` and ``dtype`` whose memory is the file ``name``."""
        import torch

        if name in self._maps:
            raise ValueError(f"mapped tensor {name!r} exists")
        shape = tuple(int(x) for x in shape)
        count = 1
        for x in shape:
            count *= x
        itemsize = torch.empty((), dtype=dtype).element_size()
        path = self.directory / f"{name}.bin"
        with open(path, "wb") as fh:
            fh.truncate(count * itemsize)                     # a sparse file of zeros
        flat = torch.from_file(str(path), shared=True, size=count, dtype=dtype)
        out = flat.reshape(shape)
        self._maps[name] = (out, int(flat.data_ptr()), count * itemsize)
        self._owned.add(int(flat.data_ptr()))
        return out

    def masters(self, name: str, shape) -> MappedMasters:
        return MappedMasters(self, name, tuple(shape))

    def rows(self, name: str, width: int, dtype, places: int) -> MappedRows:
        return MappedRows(self, name, width, dtype, places)

    def row(self, name: str, place: int, width: int, dtype, places: int):
        """The tensor over place ``place`` of the row file ``name`` (made on first use; a place is a
        whole number of pages, so one row's pages can be handed back without touching another's)."""
        import numpy as np
        import torch

        held = self._row_maps.get((name, int(place)))
        if held is not None:
            return held[0]
        itemsize = torch.empty((), dtype=dtype).element_size()
        entry = self._row_files.get(name)
        if entry is None:
            stride = -(-(int(width) * itemsize) // _ROW_ALIGN) * _ROW_ALIGN
            path = self.directory / f"{name}.rows"
            with open(path, "w+b") as fh:
                fh.truncate(stride * int(places))             # sparse: a place costs disk when written
                # ONE mapping for the whole table (address space only until a place is written).  A mapping
                # a row would hold one file descriptor a row: 256 rows an expert pass a process's limit of
                # 1,024 descriptors in the first slot that fills (found on Linux: folds then fail).
                mapping = mmap.mmap(fh.fileno(), stride * int(places), access=mmap.ACCESS_WRITE)
            entry = self._row_files[name] = (mapping, stride)
        mapping, stride = entry
        carrier = {2: np.int16, 4: np.float32, 1: np.int8, 8: np.float64}[itemsize]
        # a tensor whose storage is exactly this place's bytes (saving it writes one row, not the table)
        flat = torch.from_numpy(np.frombuffer(mapping, dtype=carrier, count=int(width), offset=stride * int(place)))
        out = flat if flat.dtype == dtype else flat.view(dtype)
        self._row_maps[(name, int(place))] = (out, mapping, int(out.data_ptr()), stride)
        self._owned.add(int(out.data_ptr()))
        return out

    def drop_row(self, name: str, place: int) -> None:
        """A place no live row occupies: its pages go back, the mapping stays for the next row."""
        held = self._row_maps.get((name, int(place)))
        if held is not None:
            _madvise(held[2], held[3], MADV_DONTNEED)

    def owns(self, tensor) -> bool:
        try:
            return int(tensor.data_ptr()) in self._owned
        except Exception:  # noqa: BLE001
            return False

    def mapped_bytes(self) -> int:
        return sum(n for _t, _a, n in self._maps.values()) + sum(h[3] for h in self._row_maps.values())

    def release(self) -> int:
        """Hand every mapped page back to the kernel.  Nothing is lost (module docstring)."""
        done = 0
        for _tensor, addr, nbytes in self._maps.values():
            if _madvise(addr, nbytes, MADV_DONTNEED) == 0:
                done += nbytes
            else:
                self.release_errors += 1
        for _tensor, _mapping, addr, nbytes in self._row_maps.values():
            if _madvise(addr, nbytes, MADV_DONTNEED) == 0:
                done += nbytes
            else:
                self.release_errors += 1
        self.releases += 1
        return done

    def evict_page_cache(self) -> int:
        """Measurement aid: write the bank's changed pages to its files and ask the kernel to drop the files
        from its page cache, so that the next fold reads from the disk.  Returns the files asked."""
        self.release()
        asked = 0
        for path in sorted(self.directory.iterdir()):
            try:
                fd = os.open(str(path), os.O_RDWR)
            except OSError:
                continue
            try:
                os.fsync(fd)
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    asked += 1
            finally:
                os.close(fd)
        return asked

    def close(self) -> None:
        self._maps.clear()
        self._row_maps.clear()
        self._row_files.clear()          # a table's mapping ends with the last tensor over it
        self._owned.clear()
        shutil.rmtree(self.directory, ignore_errors=True)


def anonymous_resident_bytes(pid: int | None = None) -> int:
    """The process's memory that is NOT a file's pages: what a host must have for it.  Linux: RssAnon;
    macOS: the physical footprint (it leaves out pages of mapped files).  0 when neither is known."""
    pid = int(pid or os.getpid())
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            class _RUsageInfoV2(ctypes.Structure):
                _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
                    (n, ctypes.c_uint64) for n in (
                        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins",
                        "ri_wired_size", "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
                        "ri_proc_exit_abstime", "ri_child_user_time", "ri_child_system_time",
                        "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups", "ri_child_pageins",
                        "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten",
                    )
                ]

            lib = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib")
            info = _RUsageInfoV2()
            if lib.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(2), ctypes.byref(info)) == 0:
                return int(info.ri_phys_footprint)
        except Exception:  # noqa: BLE001
            pass
    return 0
