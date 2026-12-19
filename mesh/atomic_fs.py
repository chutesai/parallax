"""Atomic filesystem operations shared by the launcher and participant."""

import ctypes
import os
from pathlib import Path
import sys


def _libc() -> ctypes.CDLL:
    libc = getattr(_libc, "handle", None)
    if libc is None:
        libc = ctypes.CDLL(None, use_errno=True)
        if sys.platform == "darwin":
            fn = libc.renamex_np
            fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
        elif sys.platform.startswith("linux"):
            fn = libc.renameat2
            fn.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            fn.restype = ctypes.c_int
        _libc.handle = libc
    return libc


def rename_exclusive(src: Path, dst: Path) -> None:
    """Atomically move a file or directory without replacing an existing name."""
    src_b = os.fsencode(src)
    dst_b = os.fsencode(dst)
    try:
        libc = _libc()
    except AttributeError as exc:
        raise NotImplementedError("exclusive rename is unavailable") from exc
    ctypes.set_errno(0)
    if sys.platform == "darwin":
        rc = libc.renamex_np(src_b, dst_b, 0x4)
    elif sys.platform.startswith("linux"):
        rc = libc.renameat2(-100, src_b, -100, dst_b, 1)
    else:
        raise NotImplementedError("exclusive rename is unavailable")
    if rc == 0:
        return
    err = ctypes.get_errno()
    raise OSError(err, os.strerror(err), str(src), None, str(dst))
