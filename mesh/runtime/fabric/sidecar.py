"""Localhost client for the pxp2p sidecar.

The sidecar is the only process that speaks libp2p. Python never
binds a WAN socket: it POSTs to 127.0.0.1 and the sidecar dials out
(trainers) or listens (syncers). Control traffic is JSON; bulk
push/fetch is raw bytes so a 28 MB contribution is not base64'd on
the training host.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any


class SidecarError(RuntimeError):
    """The local sidecar refused or could not complete a request."""


class SidecarTransientError(SidecarError):
    """Transport-level failure (daemon down, timeout, 5xx): retry."""


class SidecarTerminalError(SidecarError):
    """Configuration fault (bad address, identity mismatch): retrying
    the identical request can never succeed."""


# 5xx from the ctl port means the daemon or the swarm behind it choked,
# not that the request was wrong.
_TRANSIENT_HTTP = frozenset({500, 502, 503, 504})

# The Rust side prefixes latched configuration faults so Python can stop
# retrying them (see h_connect / reconcile.rs terminal classification).
_TERMINAL_MARKERS = ("terminal:", "config:")


def _http_error_cls(code: int) -> type[SidecarError]:
    return SidecarTransientError if code in _TRANSIENT_HTTP else SidecarError


def _ok_false_error(what: str, out: dict) -> SidecarError:
    error = str(out.get("error") or out)
    state = str(out.get("state") or "")
    if state == "terminal" or error.startswith(_TERMINAL_MARKERS):
        return SidecarTerminalError(f"{what} failed: {error}")
    if state == "pending" or "timeout" in error:
        return SidecarTransientError(f"{what} failed: {error}")
    return SidecarError(f"{what} failed: {error}")


def _url(base: str, path: str, query: dict | None = None) -> str:
    url = base.rstrip("/") + path
    if query:
        url += "?" + urllib.parse.urlencode(query)
    return url


@dataclass
class Sidecar:
    """One pxp2p control port."""

    ctl: str = "http://127.0.0.1:4401"
    timeout_s: float = 30.0
    # urllib HTTP/1.1 to one ctl port is not safe across the fabric
    # pump workers. Concurrent POST /publish returned Broken pipe
    # (aa15: Poll replies dropped, heartbeats stayed blind). Bulk
    # push/fetch keep their own connections and must not take this lock.
    _json_lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )
    # Publish used to share _json_lock with GET /messages. When gossipsub
    # send queues filled, POST /publish parked the lock and drain could
    # not harvest Deliver/Poll replies (ae40 HOL 600s+ with inflight=1).
    _publish_lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )

    def _json(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        *,
        timeout: float | None = None,
        query: dict | None = None,
        check_ok: bool = False,
    ) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            _url(self.ctl, path, query),
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with self._json_lock:
                with urllib.request.urlopen(
                    req, timeout=timeout or self.timeout_s
                ) as resp:
                    raw = resp.read()
                    if not raw:
                        out: dict = {}
                    elif raw[:1] in (b"{", b"["):
                        out = json.loads(raw.decode())
                    else:
                        out = {"raw": raw}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise _http_error_cls(exc.code)(
                f"{method} {path} -> {exc.code}: {detail[:200]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SidecarTransientError(f"{method} {path} failed: {exc}") from exc
        # HTTP 200 + {ok:false} was invisible: the keep loop "succeeded"
        # forever against dials that never established (B3 root cause 2).
        if check_ok and out.get("ok") is False:
            raise _ok_false_error(f"{method} {path}", out)
        return out

    def id(self) -> dict:
        return self._json("GET", "/id")

    def health(self) -> dict:
        return self._json("GET", "/health")

    def listen_addrs(self) -> list[str]:
        return list(self.id().get("addrs") or [])

    def peer_id(self) -> str:
        info = self.id()
        if info.get("peer_id"):
            return str(info["peer_id"])
        addrs = info.get("addrs") or []
        if addrs:
            return str(addrs[0]).rsplit("/p2p/", 1)[-1]
        return ""

    def announce(self, cids: list[str]) -> dict:
        return self._json("POST", "/announce", {"cids": list(cids)})

    def providers(self, cid: str) -> list[str]:
        return list(
            self._json("GET", f"/providers/{urllib.parse.quote(cid, safe='')}").get(
                "providers"
            )
            or []
        )

    def status(self, *, timeout: float = 5.0) -> dict:
        """Daemon self-description: boot_id, desired/active peers + topics,
        backoff state, last TX/RX. Short timeout: this is a liveness probe
        and must never park a recovery loop."""
        return self._json("GET", "/status", timeout=timeout, check_ok=False)

    def boot_id(self, *, timeout: float = 5.0) -> str:
        """Fresh UUID per daemon start; '' against a daemon without /status."""
        try:
            return str(self.status(timeout=timeout).get("boot_id") or "")
        except SidecarError as exc:
            if "-> 404" in str(exc):
                return ""
            raise

    def connect(
        self,
        addr: str,
        *,
        extra: bool = False,
        required: bool = True,
        wait_s: float | None = None,
    ) -> dict:
        body: dict = {"addr": addr, "extra": extra, "required": required}
        if wait_s is not None:
            body["wait_s"] = float(wait_s)
        timeout = (wait_s if wait_s is not None else 30.0) + 5.0
        return self._json(
            "POST", "/connect", body, timeout=timeout, check_ok=True
        )

    def ensure_peer(
        self,
        addr: str,
        *,
        required: bool = True,
        extra: bool = False,
        wait_s: float = 5.0,
    ) -> dict:
        """Register `addr` in the daemon's desired-peer registry.

        Registration is the point: the daemon then dials forever with
        backoff. `state: pending` is therefore returned, not raised —
        only terminal config faults and transport failures raise.
        """
        try:
            return self.connect(
                addr, extra=extra, required=required, wait_s=wait_s
            )
        except SidecarTerminalError:
            raise
        except SidecarTransientError as exc:
            if "pending" in str(exc):
                return {"ok": False, "state": "pending", "error": str(exc)}
            raise

    def register_serving(
        self,
        uuid: str,
        *,
        role: str = "",
        pid: int | None = None,
        timeout: float = 5.0,
    ) -> dict:
        """Publish this Python process's serving UUID through /status."""
        body = {"uuid": str(uuid), "role": role, "pid": int(pid or os.getpid())}
        return self._json(
            "POST", "/serving", body, timeout=timeout, check_ok=True
        )

    def disconnect(self, peer: str) -> dict:
        return self._json(
            "POST", "/disconnect", {"peer": peer}, timeout=15.0, check_ok=True
        )

    def peers(self) -> list[dict]:
        return list(self._json("GET", "/peers").get("peers") or [])

    def bootstrap(self) -> dict:
        return self._json("POST", "/bootstrap", {}, check_ok=True)

    def subscribe(self, topic: str, *, timeout: float = 15.0) -> dict:
        """Raises unless the daemon reports the ACTUAL gossipsub outcome ok."""
        return self._json(
            "POST", "/subscribe", {"topic": topic}, timeout=timeout, check_ok=True
        )

    def publish(self, topic: str, data: str, *, loopback: bool = False) -> dict:
        payload = json.dumps(
            {"topic": topic, "data": data, "loopback": loopback}
        ).encode()
        req = urllib.request.Request(
            _url(self.ctl, "/publish"),
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._publish_lock:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = resp.read()
                    if not raw:
                        out: dict = {}
                    elif raw[:1] in (b"{", b"["):
                        out = json.loads(raw.decode())
                    else:
                        out = {"raw": raw}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise _http_error_cls(exc.code)(
                f"POST /publish -> {exc.code}: {detail[:200]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SidecarTransientError(f"POST /publish failed: {exc}") from exc
        if out.get("ok") is False:
            raise _ok_false_error(f"publish {topic}", out)
        return out

    def messages(
        self,
        topic: str | None = None,
        *,
        wait_ms: int = 0,
    ) -> list[Any]:
        query: dict = {}
        if topic:
            query["topic"] = topic
        wait_ms = max(0, int(wait_ms or 0))
        if wait_ms:
            query["wait_ms"] = wait_ms
        # Long-poll must not hold _json_lock: a 1s GET would stall
        # subscribe/connect/health on the same ctl (aa15 class).
        if wait_ms:
            url = _url(self.ctl, "/messages", query or None)
            req = urllib.request.Request(url, method="GET")
            try:
                with urllib.request.urlopen(
                    req, timeout=max(self.timeout_s, wait_ms / 1000.0 + 2.0)
                ) as resp:
                    raw = resp.read()
                    if not raw:
                        return []
                    body = json.loads(raw.decode()) if raw[:1] in (b"{", b"[") else {}
                    return list(body.get("messages") or [])
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")
                raise _http_error_cls(exc.code)(
                    f"GET /messages -> {exc.code}: {detail[:200]}"
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise SidecarTransientError(
                    f"GET /messages failed: {exc}"
                ) from exc
        return list(
            self._json("GET", "/messages", query=query or None).get("messages")
            or []
        )

    def push(
        self,
        peer: str,
        cid: str,
        payload: bytes,
        *,
        timeout: float | None = None,
        channel: str | None = None,
        owner: int | None = None,
    ) -> None:
        query: dict = {"peer": peer, "cid": cid}
        if channel:
            query["ch"] = channel
        if owner is not None:
            query["owner"] = int(owner)
        if timeout is None:
            # Evidence HOL (ae39): a 200s HTTP wait * 3 retries parked
            # one Deliver.future for ~10-15 min, so Relora never saw
            # remote rows (nodes=1/4) while CSRDA on ckpt was healthy.
            timeout = float(os.environ.get("MESH_PX_PUSH_TIMEOUT_S", "25") or 25)
        req = urllib.request.Request(
            _url(self.ctl, "/push", query),
            data=payload,
            method="POST",
            headers={"Content-Type": "application/octet-stream"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise SidecarError(f"push {cid} -> {resp.status}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise _http_error_cls(exc.code)(
                f"push {cid} -> {exc.code}: {detail[:200]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SidecarTransientError(f"push {cid} failed: {exc}") from exc

    def fetch(
        self,
        cid: str,
        *,
        peer: str | None = None,
        range: tuple[int, int] | None = None,
        size_only: bool = False,
        timeout: float | None = None,
        channel: str | None = None,
        owner: int | None = None,
    ) -> bytes:
        if timeout is None:
            # Outward ladder: HTTP must outlive the libp2p request
            # timeout (default 180s). 45s ctl used to expire while the
            # rr lane was still in flight and surface as 502/404.
            timeout = 200.0 if channel == "ctl" else 200.0
        body: dict = {"cid": cid, "size_only": size_only}
        if peer:
            body["peer"] = peer
        if range is not None:
            body["range"] = [int(range[0]), int(range[1])]
        if channel:
            body["ch"] = channel
        if owner is not None:
            body["owner"] = int(owner)
        req = urllib.request.Request(
            _url(self.ctl, "/fetch"),
            data=json.dumps(body).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise _http_error_cls(exc.code)(
                f"fetch {cid} -> {exc.code}: {detail[:200]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SidecarTransientError(f"fetch {cid} failed: {exc}") from exc

    def sign_auth(self, request: dict) -> dict:
        return self._json("POST", "/sign_auth", request, check_ok=True)

    def store_root(self) -> str:
        return os.environ.get("MESH_PX_ROOT", "pxdata/blocks")

    @staticmethod
    def cid_of(payload: bytes) -> str:
        return "blake2b:" + hashlib.blake2b(payload, digest_size=32).hexdigest()

    def _block_path(self, cid: str) -> str:
        hexd = cid.split(":", 1)[-1]
        return os.path.join(self.store_root(), "blocks", hexd[:2], hexd[2:4], hexd)

    def _put_disk(self, payload: bytes) -> str:
        cid = self.cid_of(payload)
        path = self._block_path(cid)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + f".tmp{os.getpid()}"
            with open(tmp, "wb") as handle:
                handle.write(payload)
            os.replace(tmp, path)
        try:
            self.announce([cid])
        except SidecarError:
            pass
        return cid

    def _get_disk(self, cid: str) -> bytes:
        path = self._block_path(cid)
        with open(path, "rb") as handle:
            data = handle.read()
        if self.cid_of(data) != cid:
            raise SidecarError(f"corrupt block {cid}")
        return data

    def put(self, payload: bytes, *, timeout: float = 120.0) -> str:
        req = urllib.request.Request(
            _url(self.ctl, "/put"),
            data=payload,
            method="POST",
            headers={"Content-Type": "application/octet-stream"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode() or "{}")
            cid = str(body.get("cid") or "")
            if cid:
                return cid
        except urllib.error.HTTPError as exc:
            # 404: no HTTP /put (in-process tests). 500: pxp2p CAS
            # ENOENT on a missing shard dir (relay_d ae38 tree Fetch).
            # Both fall through to the on-disk tree GET /block reads.
            if exc.code not in (404, 500):
                detail = exc.read().decode("utf-8", "replace")
                raise _http_error_cls(exc.code)(
                    f"put -> {exc.code}: {detail[:200]}"
                ) from exc
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        last: BaseException | None = None
        for attempt in range(3):
            try:
                return self._put_disk(payload)
            except OSError as exc:
                last = exc
                os.makedirs(os.path.dirname(self._block_path(self.cid_of(payload))), exist_ok=True)
        raise SidecarError(f"put disk failed: {last}") from last

    def get_local(self, cid: str, *, timeout: float = 30.0) -> bytes:
        req = urllib.request.Request(
            _url(self.ctl, f"/block/{urllib.parse.quote(cid, safe=':')}"),
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (404, 500):
                detail = exc.read().decode("utf-8", "replace")
                raise _http_error_cls(exc.code)(
                    f"get {cid} -> {exc.code}: {detail[:200]}"
                ) from exc
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        try:
            return self._get_disk(cid)
        except OSError as exc:
            raise SidecarError(f"get {cid} failed: {exc}") from exc

    def rpc(
        self,
        peer: str,
        payload: bytes,
        *,
        timeout: float | None = None,
        channel: str | None = None,
    ) -> bytes:
        """Unicast a control envelope over the ctl request-response lane.

        Trainers dial; they never listen (INV-2). The reply IS the RPC
        result — no gossip _reply matching, no inflight resend.
        """
        if timeout is None:
            timeout = float(os.environ.get("MESH_FABRIC_RPC_TIMEOUT_S", "30") or 30)
        timeout = max(1.0, float(timeout))
        query: dict = {
            "peer": peer,
            "timeout_ms": int(timeout * 1000.0),
        }
        if channel:
            query["ch"] = channel
        req = urllib.request.Request(
            _url(self.ctl, "/rpc", query),
            data=payload,
            method="POST",
            headers={"Content-Type": "application/octet-stream"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout + 5.0) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise _http_error_cls(exc.code)(
                f"rpc {peer} -> {exc.code}: {detail[:200]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SidecarTransientError(f"rpc {peer} failed: {exc}") from exc

    def rpc_inbox(self, *, wait_ms: int = 0) -> list[dict]:
        """Drain inbound control RPCs. Syncers only; trainers do not listen."""
        wait_ms = max(0, int(wait_ms or 0))
        query: dict = {}
        if wait_ms:
            query["wait_ms"] = wait_ms
        url = _url(self.ctl, "/rpc_inbox", query or None)
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(
                req, timeout=max(self.timeout_s, wait_ms / 1000.0 + 2.0)
            ) as resp:
                raw = resp.read()
                if not raw:
                    return []
                body = json.loads(raw.decode()) if raw[:1] in (b"{", b"[") else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise _http_error_cls(exc.code)(
                f"GET /rpc_inbox -> {exc.code}: {detail[:200]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SidecarTransientError(f"GET /rpc_inbox failed: {exc}") from exc
        items = []
        for raw_item in list(body.get("items") or []):
            if not isinstance(raw_item, dict):
                continue
            data_hex = raw_item.get("data_hex") or ""
            try:
                data = bytes.fromhex(data_hex) if data_hex else b""
            except ValueError:
                continue
            items.append(
                {
                    "id": int(raw_item.get("id") or 0),
                    "from": str(raw_item.get("from") or ""),
                    "data": data,
                }
            )
        return items

    def rpc_reply(self, rpc_id: int, payload: bytes, *, timeout: float = 15.0) -> None:
        # rr-lane replies bypass bus.send, so the serving-identity stamp
        # (B3+ reply fencing) happens here. Non-envelope payloads pass
        # through untouched.
        try:
            from mesh.runtime.fabric.protocol import Envelope, stamp_identity

            payload = stamp_identity(Envelope.decode(payload)).encode()
        except Exception:  # noqa: BLE001 - opaque payloads stay opaque
            pass
        query = {"id": int(rpc_id)}
        req = urllib.request.Request(
            _url(self.ctl, "/rpc_reply", query),
            data=payload,
            method="POST",
            headers={"Content-Type": "application/octet-stream"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise SidecarError(f"rpc_reply {rpc_id} -> {resp.status}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise _http_error_cls(exc.code)(
                f"rpc_reply {rpc_id} -> {exc.code}: {detail[:200]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SidecarTransientError(
                f"rpc_reply {rpc_id} failed: {exc}"
            ) from exc
