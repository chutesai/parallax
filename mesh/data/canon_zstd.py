"""Thread-safe native zstd compression/decompression without mandatory wheel deps.

Uses ``zstandard`` when installed, falls back to Python 3.14 ``compression.zstd``,
and finally binds ``libzstd`` directly via ``ctypes`` for native C throughput.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import threading
from pathlib import Path

__all__ = ["compress", "decompress", "backend_name", "frame_layout"]

_TLS = threading.local()
_BACKEND: str | None = None
_LIBZSTD: ctypes.CDLL | None = None


def _init_backend() -> str:
    global _BACKEND, _LIBZSTD
    if _BACKEND is not None:
        return _BACKEND
    try:
        import zstandard  # noqa: F401
        _BACKEND = "zstandard"
        return _BACKEND
    except ImportError:
        pass
    try:
        from compression import zstd as _py_zstd  # type: ignore[import-not-found]  # noqa: F401
        _BACKEND = "compression.zstd"
        return _BACKEND
    except ImportError:
        pass
    candidates = [
        "/opt/homebrew/lib/libzstd.1.dylib",
        "/usr/local/lib/libzstd.1.dylib",
        "libzstd.1.dylib",
        "libzstd.so.1",
        "libzstd.so",
    ]
    found = ctypes.util.find_library("zstd")
    if found:
        candidates.insert(0, found)
    last_err: Exception | None = None
    for cand in candidates:
        if "/" in cand and not Path(cand).exists():
            continue
        try:
            lib = ctypes.CDLL(cand)
            lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
            lib.ZSTD_compressBound.restype = ctypes.c_size_t
            lib.ZSTD_compress.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_int,
            ]
            lib.ZSTD_compress.restype = ctypes.c_size_t
            lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.ZSTD_getFrameContentSize.restype = ctypes.c_uint64
            lib.ZSTD_decompress.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t,
            ]
            lib.ZSTD_decompress.restype = ctypes.c_size_t
            lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
            lib.ZSTD_isError.restype = ctypes.c_uint
            lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
            lib.ZSTD_getErrorName.restype = ctypes.c_char_p
            _LIBZSTD = lib
            _BACKEND = "ctypes-libzstd"
            return _BACKEND
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f"no zstd backend available (tried zstandard, compression.zstd, libzstd: {last_err})")


def backend_name() -> str:
    return _init_backend()


def compress(data: bytes | memoryview, *, level: int = 3) -> bytes:
    backend = _init_backend()
    raw = bytes(data) if not isinstance(data, (bytes, bytearray)) else data
    if backend == "zstandard":
        cctx = getattr(_TLS, "cctx", None)
        if cctx is None or getattr(_TLS, "cctx_level", None) != level:
            import zstandard
            cctx = zstandard.ZstdCompressor(level=level, write_content_size=True, write_checksum=True)
            _TLS.cctx = cctx
            _TLS.cctx_level = level
        return cctx.compress(raw)
    if backend == "compression.zstd":
        from compression import zstd as _py_zstd  # type: ignore[import-not-found]
        return _py_zstd.compress(raw, level=level)
    lib = _LIBZSTD
    assert lib is not None
    bound = int(lib.ZSTD_compressBound(len(raw)))
    out = ctypes.create_string_buffer(bound)
    written = int(lib.ZSTD_compress(out, bound, raw, len(raw), int(level)))
    if lib.ZSTD_isError(written):
        err = lib.ZSTD_getErrorName(written).decode("utf-8", errors="replace")
        raise RuntimeError(f"ZSTD_compress failed: {err}")
    return out.raw[:written]


_ZSTD_CONTENTSIZE_UNKNOWN = (1 << 64) - 1
_ZSTD_CONTENTSIZE_ERROR = (1 << 64) - 2


_ZSTD_FRAME_MAGIC = 0xFD2FB528


def frame_layout(data: bytes | memoryview) -> tuple[int, int | None]:
    """``(compressed length, declared content size or None)`` of the zstd frame ``data`` starts with, read
    from the frame header and the 3-byte block headers alone (RFC 8878 section 3.1.1): nothing is
    decompressed or allocated, and the answer does not depend on which zstd binding is installed.
    ValueError when ``data`` does not start with one complete, well-formed zstd frame (a skippable frame
    is not one). A caller that must receive exactly one frame compares the length with ``len(data)``."""
    n = len(data)
    if n < 6:
        raise ValueError("truncated zstd frame")
    if int.from_bytes(bytes(data[:4]), "little") != _ZSTD_FRAME_MAGIC:
        raise ValueError("not a zstd frame")
    fhd = data[4]
    fcs_flag, single_segment, has_checksum, dict_flag = fhd >> 6, (fhd >> 5) & 1, (fhd >> 2) & 1, fhd & 3
    if fhd & 0x08:
        raise ValueError("reserved zstd frame header bit set")
    off = 5 + (0 if single_segment else 1) + (0, 1, 2, 4)[dict_flag]
    size = (1 if single_segment else 0, 2, 4, 8)[fcs_flag]
    if n < off + size:
        raise ValueError("truncated zstd frame header")
    declared: int | None = None
    if size:
        declared = int.from_bytes(bytes(data[off:off + size]), "little") + (256 if size == 2 else 0)
    off += size
    while True:
        if n < off + 3:
            raise ValueError("truncated zstd frame: a block header is missing")
        head = data[off] | (data[off + 1] << 8) | (data[off + 2] << 16)
        last, kind, block = head & 1, (head >> 1) & 3, head >> 3
        if kind == 3:
            raise ValueError("reserved zstd block type")
        off += 3 + (1 if kind == 1 else block)
        if off > n:
            raise ValueError("truncated zstd frame: a block is cut short")
        if last:
            break
    if has_checksum:
        off += 4
        if off > n:
            raise ValueError("truncated zstd frame: the checksum is missing")
    return off, declared


def decompress(data: bytes | memoryview, *, expected_size: int | None = None) -> bytes:
    """The content of ``data``. With ``expected_size`` the output is exactly that long or the call raises
    ValueError, and no more than about ``expected_size`` bytes are ever produced or allocated, whatever the
    frame header declares (or does not declare) and whichever binding is installed."""
    backend = _init_backend()
    raw = bytes(data) if not isinstance(data, (bytes, bytearray)) else data
    if expected_size is not None:
        expected_size = int(expected_size)
        if expected_size < 0:
            raise ValueError("negative expected_size")
    if backend == "zstandard":
        import zstandard
        dctx = getattr(_TLS, "dctx", None)
        if dctx is None:
            dctx = zstandard.ZstdDecompressor()
            _TLS.dctx = dctx
        try:
            if expected_size is not None:
                # This binding allocates what the frame header declares, and treats a limit of 0 as none:
                # read the header first and never hand it a frame it would size by itself.
                declared = frame_layout(raw)[1]
                if declared is not None and declared != expected_size:
                    raise ValueError(f"zstd frame declares {declared} bytes, expected {expected_size}")
                if declared is not None and expected_size > 0:
                    out = dctx.decompress(raw, max_output_size=expected_size)
                else:
                    import io as _io
                    with dctx.stream_reader(_io.BytesIO(raw)) as rdr:
                        out = rdr.read(expected_size + 1)
            else:
                import io as _io
                try:
                    out = dctx.decompress(raw)
                except Exception:
                    with dctx.stream_reader(_io.BytesIO(raw)) as rdr:
                        out = rdr.read()
        except zstandard.ZstdError as exc:
            raise ValueError(f"zstd decompress failed: {exc}") from exc
        if expected_size is not None and len(out) != expected_size:
            raise ValueError(f"zstd decompressed {len(out)} bytes, expected {expected_size}")
        return out
    if backend == "compression.zstd":
        from compression import zstd as _py_zstd  # type: ignore[import-not-found]
        try:
            if expected_size is not None:
                parts: list[bytes] = []
                total = 0
                rest = raw
                while rest:                                  # frame after frame, as the one-shot call reads them
                    dec = _py_zstd.ZstdDecompressor()
                    part = dec.decompress(rest, max_length=expected_size - total + 1)
                    total += len(part)
                    if total > expected_size:
                        raise ValueError(f"zstd content exceeds the expected {expected_size} bytes")
                    if not dec.eof:
                        raise ValueError("truncated zstd frame")
                    parts.append(part)
                    rest = dec.unused_data
                out = b"".join(parts)
            else:
                out = _py_zstd.decompress(raw)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"zstd decompress failed: {exc}") from exc
        if expected_size is not None and len(out) != expected_size:
            raise ValueError(f"zstd decompressed {len(out)} bytes, expected {expected_size}")
        return out
    lib = _LIBZSTD
    assert lib is not None
    frame_size = int(lib.ZSTD_getFrameContentSize(raw, len(raw)))
    if frame_size == _ZSTD_CONTENTSIZE_ERROR:
        raise ValueError("invalid zstd frame header")
    if expected_size is not None:
        dst_cap = int(expected_size)
    elif frame_size != _ZSTD_CONTENTSIZE_UNKNOWN:
        dst_cap = frame_size
    else:
        raise ValueError("zstd frame content size unknown and no expected_size provided")
    out_buf = ctypes.create_string_buffer(dst_cap)
    n = int(lib.ZSTD_decompress(out_buf, dst_cap, raw, len(raw)))
    if lib.ZSTD_isError(n):
        err = lib.ZSTD_getErrorName(n).decode("utf-8", errors="replace")
        raise ValueError(f"ZSTD_decompress failed: {err}")
    if expected_size is not None and n != expected_size:
        raise ValueError(f"zstd decompressed {n} bytes, expected {expected_size}")
    return out_buf.raw[:n]
