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
