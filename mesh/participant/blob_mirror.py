"""Content-addressed blob mirrors and a write-through local blob cache for learners.

Every blob of a run's native export is named by its CID (sha256 of its bytes).  A blob
can therefore come from ANY source: the reader recomputes the CID and drops bytes that
do not match.  This module adds two untrusted sources in front of the relays:

* a mirror: a plain HTTP server that returns the bytes of ``<url>/<cid hex>``.  It holds
  no key and signs nothing; a wrong or missing answer only sends the reader on to the
  next source.  ``serve`` below is such a server over a directory of ``<cid hex>`` files;
  any static file server or object store does the same job.
* a write-through cache: verified blobs are stored as ``<directory>/<cid hex>`` so an
  interrupted download resumes where it stopped, a returning learner does not download
  again, and the directory can be handed to another learner as files.

A mirror is a server-side role, like a corpus replica: learners dial relays and servers, never each other.

Nothing here is used unless the learner-local options name a mirror or a cache.
"""
from __future__ import annotations

import http.client
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from mesh.wire import ids

_HEX = frozenset('0123456789abcdef')
_NAME_LEN = 72  # 36-byte CID in hex


def is_blob_name(name) -> bool:
    return type(name) is str and len(name) == _NAME_LEN and set(name) <= _HEX \
        and bytes.fromhex(name).startswith(ids.CID_PREFIX)


class MirrorClient:
    """Fetch blobs by CID from untrusted HTTP mirrors, one keep-alive connection per thread.

    ``get`` returns bytes whose CID equals the requested CID, or None.  A mirror that
    fails or lies is skipped for ``retry_after_s`` and the next one is tried.
    """

    def __init__(self, urls, *, timeout_s=10.0, retry_after_s=15.0, failures_before_down=8):
        self.urls = tuple(str(u).rstrip('/') for u in urls)
        self.timeout_s = float(timeout_s)
        self.retry_after_s = float(retry_after_s)
        self.failures_before_down = int(failures_before_down)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._down_until = {}
        self._failures = {}
        self.fetches = 0
        self.bytes = 0
        self.rejected = 0
        self.errors = 0

    def _connection(self, url):
        conns = getattr(self._local, 'conns', None)
        if conns is None:
            conns = self._local.conns = {}
        conn = conns.get(url)
        if conn is None:
            parts = urlsplit(url)
            cls = http.client.HTTPSConnection if parts.scheme == 'https' else http.client.HTTPConnection
            conn = conns[url] = cls(parts.netloc, timeout=self.timeout_s)
        return conn

    def _drop(self, url):
        conns = getattr(self._local, 'conns', None) or {}
        conn = conns.pop(url, None)
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    def _fetch_one(self, url, name, limit):
        base = urlsplit(url).path.rstrip('/')
        # A refused or reset connection is normal when many threads open connections at once
        # (the server's listen queue is short) and when a keep-alive connection went stale:
        # retry on a fresh connection, with a short pause, before calling it a failure.
        for attempt in range(4):
            conn = self._connection(url)
            try:
                conn.request('GET', f'{base}/{name}')
                resp = conn.getresponse()
                length = resp.getheader('Content-Length')
                if resp.status != 200 or length is None or int(length) > limit:
                    resp.read()
                    return None
                return resp.read()
            except (OSError, http.client.HTTPException, ValueError):
                self._drop(url)
                if attempt == 3:
                    raise
                time.sleep(0.02 * (attempt + 1))
        return None

    def get(self, cid, limit):
        if not ids.is_cid(cid):
            return None
        name = cid.hex()
        now = time.monotonic()
        for url in self.urls:
            with self._lock:
                if self._down_until.get(url, 0.0) > now:
                    continue
            try:
                raw = self._fetch_one(url, name, limit)
            except (OSError, http.client.HTTPException, ValueError):
                with self._lock:
                    self.errors += 1
                    self._failures[url] = self._failures.get(url, 0) + 1
                    if self._failures[url] >= self.failures_before_down:
                        # Only a mirror that keeps failing is set aside, and only for a while.
                        self._down_until[url] = now + self.retry_after_s
                        self._failures[url] = 0
                continue
            with self._lock:
                self._failures[url] = 0
            if raw is None:
                continue
            if len(raw) > limit or ids.cid(raw) != cid:
                with self._lock:
                    self.rejected += 1
                continue
            with self._lock:
                self.fetches += 1
                self.bytes += len(raw)
            return raw
        return None


def store_blob(directory, cid, raw) -> bool:
    """Store one VERIFIED blob as ``<directory>/<cid hex>``; never leaves a partial file under that name.

    The caller stores only after the cache failed to serve the blob, so an existing file of that name
    is either the same bytes written by another thread or a damaged copy: it is replaced either way.
    """
    directory = Path(directory)
    final = directory / cid.hex()
    try:
        if final.stat().st_size == len(raw) and final.read_bytes() == raw:
            return False
    except OSError:
        pass
    tmp = directory / f'.{cid.hex()}.{os.getpid()}.{threading.get_ident()}.tmp'
    try:
        with open(tmp, 'wb') as fh:
            fh.write(raw)
            fh.flush()
            if len(raw) >= 65536 and hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                try:
                    os.fdatasync(fh.fileno()) if hasattr(os, 'fdatasync') else os.fsync(fh.fileno())
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        os.replace(tmp, final)
        return True
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        return False


class BoundedBlobCache:
    """The write-through cache directory with a size bound and a floor of free disk space.

    Every file is named by its CID and is checked against it by the reader on every use, so this
    class decides only WHAT IS KEPT, never what is trusted.  A blob is "used" when it is written
    or served; the time of its last use is the file's modification time.

    * Over the bound (or under the floor of free space), blobs that this process has not used go,
      least recently used first.  If that does not make room, the new blob is simply not kept.
    * ``note_export_root``: the cache remembers which export it last served and since when.  When
      a later process reads the SAME export again, whatever was not used since that export was
      first seen belonged only to an older one and is removed.

    A wrong decision here costs a download, nothing else.
    """

    STATE_NAME = '.export_root.json'

    def __init__(self, directory, *, max_bytes=0, min_free_bytes=0):
        self.directory = Path(directory)
        self.max_bytes = int(max_bytes)
        self.min_free_bytes = int(min_free_bytes)
        self._lock = threading.Lock()
        self._started = time.time()
        self._files = {}       # name -> [size, last use]
        self._used = set()     # names written or served by this process
        self._bytes = 0
        self.evicted = 0
        self.evicted_bytes = 0
        self.not_kept = 0
        self.not_kept_low_disk = 0            # of not_kept: refused by the floor of free disk
        self.free_bytes_at_last_refusal = None
        self.superseded = 0
        self.superseded_bytes = 0
        try:
            for entry in os.scandir(self.directory):
                if is_blob_name(entry.name):
                    st = entry.stat()
                    self._files[entry.name] = [st.st_size, st.st_mtime]
                    self._bytes += st.st_size
        except OSError:
            pass

    @property
    def bytes(self) -> int:
        return self._bytes

    def _free_bytes(self) -> int:
        try:
            st = os.statvfs(self.directory)
            return st.f_bavail * st.f_frsize
        except OSError:
            return 1 << 62

    def _remove(self, name) -> int:
        size = self._files.pop(name, [0, 0])[0]
        try:
            os.unlink(self.directory / name)
        except OSError:
            pass
        self._bytes -= size
        return size

    def used(self, cid) -> None:
        """A verified blob was served from the cache: remember it is in use."""
        name = cid.hex()
        now = time.time()
        with self._lock:
            row = self._files.get(name)
            if row is None:
                return
            first = name not in self._used
            self._used.add(name)
            row[1] = now
        if first:
            try:
                os.utime(self.directory / name, (now, now))
            except OSError:
                pass

    def _make_room(self, need) -> bool:
        def short():
            over = self._bytes + need - self.max_bytes if self.max_bytes else 0
            low = self.min_free_bytes + need - self._free_bytes() if self.min_free_bytes else 0
            return max(over, low)
        if short() <= 0:
            return True
        for name in sorted((n for n in self._files if n not in self._used), key=lambda n: self._files[n][1]):
            if short() <= 0:
                break
            self.evicted += 1
            self.evicted_bytes += self._remove(name)
        return short() <= 0

    def store(self, cid, raw) -> bool:
        name = cid.hex()
        with self._lock:
            known = name in self._files
            if not known and not self._make_room(len(raw)):
                self.not_kept += 1
                free = self._free_bytes()
                if self.min_free_bytes and free < self.min_free_bytes + len(raw):
                    self.not_kept_low_disk += 1
                    self.free_bytes_at_last_refusal = free
                    if self.not_kept_low_disk == 1:
                        # said once: a cache that keeps nothing makes every restart a full download
                        print(f'BLOB_CACHE_NOT_KEEPING free_gib={free / (1 << 30):.2f} '
                              f'floor_gib={self.min_free_bytes / (1 << 30):.2f} dir={self.directory}', flush=True)
                return False
        written = store_blob(self.directory, cid, raw)
        with self._lock:
            if written or known:
                if name not in self._files:
                    self._bytes += len(raw)
                self._files[name] = [len(raw), time.time()]
                self._used.add(name)
        return written

    def note_export_root(self, root_cid) -> None:
        """Called when a process learns which export it reads; see the class comment."""
        import json
        root = root_cid.hex() if isinstance(root_cid, (bytes, bytearray)) else str(root_cid)
        path = self.directory / self.STATE_NAME
        with self._lock:
            if getattr(self, '_root_noted', None) == root:
                return
            self._root_noted = root
            try:
                state = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                state = {}
            if state.get('root') == root and type(state.get('since')) in (int, float):
                since = float(state['since'])
                for name in [n for n, row in self._files.items() if row[1] < since and n not in self._used]:
                    self.superseded += 1
                    self.superseded_bytes += self._remove(name)
                return
            tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
            try:
                tmp.write_text(json.dumps({'root': root, 'since': self._started}) + '\n', encoding='utf-8')
                os.replace(tmp, path)
            except OSError:
                pass

    def stats(self) -> dict:
        with self._lock:
            return dict(files=len(self._files), bytes=self._bytes, max_bytes=self.max_bytes,
                        evicted=self.evicted, evicted_bytes=self.evicted_bytes, not_kept=self.not_kept,
                        not_kept_low_disk=self.not_kept_low_disk, min_free_bytes=self.min_free_bytes,
                        free_bytes_at_last_refusal=self.free_bytes_at_last_refusal,
                        superseded=self.superseded, superseded_bytes=self.superseded_bytes)


def make_handler(directory):
    root = Path(directory)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *_args):
            return

        def _refuse(self, code):
            self.send_response(code)
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self):  # noqa: N802
            name = self.path.rsplit('/', 1)[-1]
            if not is_blob_name(name):
                return self._refuse(404)
            try:
                fd = os.open(root / name, os.O_RDONLY)
            except OSError:
                return self._refuse(404)
            try:
                size = os.fstat(fd).st_size
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(size))
                self.end_headers()
                sent = 0
                while sent < size:
                    if hasattr(os, 'sendfile'):
                        n = os.sendfile(self.wfile.fileno(), fd, sent, size - sent)
                    else:
                        buf = os.pread(fd, min(1 << 20, size - sent), sent)
                        self.wfile.write(buf)
                        n = len(buf)
                    if n <= 0:
                        break
                    sent += n
                if size >= 65536 and hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
            except OSError:
                self.close_connection = True
            finally:
                os.close(fd)

    return Handler


def serve(directory, host, port):
    """Return a started-on-demand HTTP server over a directory of ``<cid hex>`` files."""
    class _Server(ThreadingHTTPServer):
        request_queue_size = 256   # many readers open connections in the same instant
        daemon_threads = True
    return _Server((host, int(port)), make_handler(directory))


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description='Serve a directory of content-addressed blobs over HTTP (holds no key).')
    parser.add_argument('--directory', required=True)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args(argv)
    if not Path(args.directory).is_dir():
        raise SystemExit(f'not a directory: {args.directory}')
    server = serve(args.directory, args.host, args.port)
    print(f'BLOB_MIRROR_READY directory={args.directory} host={args.host} port={server.server_address[1]}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
