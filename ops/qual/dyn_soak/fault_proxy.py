"""Wave 0 per-link TCP fault proxy.

One process hosts many links. The local backend puts every trainer→relay,
relay→relay and relay→etcd connection through this proxy so partition, delay,
loss and isolate are real at the socket. The compose backend does not use it
(it uses tc netem and iptables). Stage 1 keeps the same control socket when
the bytes on the links become pxp2p instead of the stub NDJSON protocol.

Control protocol: one JSON object per connection on a UNIX socket, one JSON
object back. Modes are ``pass``, ``drop`` (close new and existing), ``blackhole``
(accept, never forward, no RST), ``delay`` (milliseconds plus jitter per chunk)
and ``loss`` (close-on-chunk probability).

A link id ``a->b`` is per directed pair. ``*->relay0`` applies to every
connection on the listen named ``relay0`` that does not have a stricter policy.
Dedicated listens (one relay→etcd pair) set ``link`` on the listen itself.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import random
import signal
import subprocess
import time


PASS = "pass"
DROP = "drop"
BLACKHOLE = "blackhole"
DELAY = "delay"
LOSS = "loss"
MODES = frozenset((PASS, DROP, BLACKHOLE, DELAY, LOSS))


class Policy:
    def __init__(self, mode: str = PASS, delay_ms: float = 0, jitter_ms: float = 0, loss_pct: float = 0):
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}")
        self.mode = mode
        self.delay_ms = max(0.0, float(delay_ms))
        self.jitter_ms = max(0.0, float(jitter_ms))
        self.loss_pct = min(100.0, max(0.0, float(loss_pct)))

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "delay_ms": self.delay_ms,
            "jitter_ms": self.jitter_ms,
            "loss_pct": self.loss_pct,
        }

    def sleep_s(self) -> float:
        if self.mode != DELAY and self.delay_ms <= 0:
            return 0.0
        span = self.jitter_ms if self.mode == DELAY else 0.0
        return max(0.0, self.delay_ms + random.uniform(-span, span)) / 1000.0


class Proxy:
    def __init__(self):
        self.listens: dict[str, dict] = {}
        self.policies: dict[str, Policy] = {}
        self.pid_roles: dict[int, str] = {}
        self._port_roles: dict[int, str] = {}
        self._port_roles_at = 0.0
        self.conns: set[asyncio.StreamWriter] = set()
        self._servers: list[asyncio.AbstractServer] = []

    def resolve(self, link_id: str, listen_name: str) -> Policy:
        specific = self.policies.get(link_id)
        wild = self.policies.get(f"*->{listen_name}")
        if specific is not None and specific.mode != PASS:
            return specific
        if wild is not None and wild.mode != PASS:
            return wild
        if specific is not None:
            return specific
        fixed = self.listens.get(listen_name, {}).get("link")
        if fixed and fixed in self.policies:
            return self.policies[fixed]
        return Policy()

    def _needs_classify(self) -> bool:
        dedicated = {info.get("link") for info in self.listens.values() if info.get("link")}
        for key, policy in self.policies.items():
            if policy.mode == PASS or key in dedicated or key.startswith("*->"):
                continue
            return True
        return False

    def role_for_port(self, port: int) -> str:
        if not self.pid_roles or not self._needs_classify():
            return "unknown"
        now = time.monotonic()
        if now - self._port_roles_at > 0.25:
            self._port_roles = snapshot_client_ports(self.pid_roles)
            self._port_roles_at = now
        return self._port_roles.get(port, "unknown")

    def classify(self, listen_name: str, writer: asyncio.StreamWriter) -> str:
        fixed = self.listens.get(listen_name, {}).get("link")
        if fixed:
            return fixed
        peer = writer.get_extra_info("peername")
        role = "unknown"
        if peer and len(peer) >= 2:
            role = self.role_for_port(int(peer[1]))
        return f"{role}->{listen_name}"

    async def add_listen(self, name: str, upstream_host: str, upstream_port: int, *,
                         host: str = "127.0.0.1", port: int = 0, link: str | None = None) -> dict:
        if name in self.listens:
            info = self.listens[name]
            return {"ok": True, "name": name, "listen": info["listen"], "already": True}

        async def _on_client(reader, writer, listen_name=name):
            await self._on_client(listen_name, reader, writer)

        server = await asyncio.start_server(_on_client, host, port)
        bound = server.sockets[0].getsockname()
        self._servers.append(server)
        self.listens[name] = {
            "server": server,
            "upstream": (upstream_host, int(upstream_port)),
            "listen": [bound[0], int(bound[1])],
            "link": link,
        }
        if link:
            self.policies.setdefault(link, Policy())
        return {"ok": True, "name": name, "listen": [bound[0], int(bound[1])]}

    async def _on_client(self, listen_name: str, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.conns.add(writer)
        try:
            await self._bridge(listen_name, reader, writer)
        finally:
            self.conns.discard(writer)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    def _policy(self, listen_name: str, writer: asyncio.StreamWriter) -> Policy:
        # Re-classify on each chunk so a fault injected after accept still hits
        # the connection, once lsof has observed the source port.
        return self.resolve(self.classify(listen_name, writer), listen_name)

    async def _bridge(self, listen_name: str, reader, writer) -> None:
        info = self.listens[listen_name]
        while True:
            policy = self._policy(listen_name, writer)
            if policy.mode == DROP:
                return
            if policy.mode == BLACKHOLE:
                try:
                    data = await asyncio.wait_for(reader.read(65536), 0.4)
                except asyncio.TimeoutError:
                    continue
                if not data:
                    return
                continue
            break
        try:
            ureader, uwriter = await asyncio.wait_for(
                asyncio.open_connection(info["upstream"][0], info["upstream"][1]), 2.0)
        except (OSError, asyncio.TimeoutError):
            return
        async def pump(src, dst):
            try:
                while True:
                    policy = self._policy(listen_name, writer)
                    if policy.mode == DROP:
                        return
                    try:
                        data = await asyncio.wait_for(src.read(65536), 0.4)
                    except asyncio.TimeoutError:
                        continue
                    if not data:
                        return
                    policy = self._policy(listen_name, writer)
                    if policy.mode == DROP:
                        return
                    if policy.mode == BLACKHOLE:
                        continue
                    if policy.mode == LOSS and random.random() * 100.0 < policy.loss_pct:
                        return
                    delay = policy.sleep_s()
                    if delay:
                        await asyncio.sleep(delay)
                    dst.write(data)
                    await dst.drain()
            except (OSError, ConnectionError, asyncio.CancelledError):
                return

        forward = asyncio.create_task(pump(reader, uwriter))
        backward = asyncio.create_task(pump(ureader, writer))
        try:
            _done, pending = await asyncio.wait({forward, backward}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        finally:
            uwriter.close()
            with contextlib.suppress(Exception):
                await uwriter.wait_closed()

    def set_policy(self, link: str, mode: str, delay_ms: float = 0, jitter_ms: float = 0, loss_pct: float = 0) -> None:
        policy = Policy(mode, delay_ms, jitter_ms, loss_pct)
        if mode == PASS:
            self.policies.pop(link, None)
        else:
            self.policies[link] = policy
        if mode == DROP:
            self._drop_matching(link)

    def _drop_matching(self, link: str) -> None:
        # Existing sockets are closed by the pump observing DROP within 0.4s.
        # Nothing else to do here; writers stay in ``conns`` until the bridge ends.
        return

    async def close(self) -> None:
        for server in self._servers:
            server.close()
        for server in self._servers:
            with contextlib.suppress(Exception):
                await server.wait_closed()
        for writer in list(self.conns):
            writer.close()
        self._servers.clear()
        self.listens.clear()

    def snapshot(self) -> dict:
        return {
            "listens": {name: {"listen": info["listen"], "upstream": list(info["upstream"]), "link": info["link"]}
                        for name, info in self.listens.items()},
            "policies": {key: policy.as_dict() for key, policy in self.policies.items()},
        }


def snapshot_client_ports(pid_roles: dict[int, str]) -> dict[int, str]:
    """Map an outbound TCP source port to a role, for the peers we started.

    Uses ``lsof`` on exact PIDs (never a name pattern). Missing ``lsof`` yields
    an empty map; wildcard policies still apply.
    """
    if not pid_roles:
        return {}
    pids = ",".join(str(pid) for pid in pid_roles)
    try:
        out = subprocess.check_output(
            ["lsof", "-nP", "-a", "-p", pids, "-iTCP", "-sTCP:ESTABLISHED", "-F", "pn"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    mapping: dict[int, str] = {}
    current = None
    for line in out.splitlines():
        if not line:
            continue
        if line[0] == "p":
            try:
                current = int(line[1:])
            except ValueError:
                current = None
        elif line[0] == "n" and current in pid_roles and "->" in line[1:]:
            left = line[1:].split("->", 1)[0]
            try:
                mapping[int(left.rsplit(":", 1)[1])] = pid_roles[current]
            except (ValueError, IndexError):
                continue
    return mapping


async def _control(proxy: Proxy, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, stop: asyncio.Event) -> None:
    try:
        raw = await reader.readline()
        if not raw:
            return
        req: dict = {}
        try:
            req = json.loads(raw)
            op = req.get("op")
            if op == "add_listen":
                reply = await proxy.add_listen(
                    req["name"], req["upstream_host"], int(req["upstream_port"]),
                    host=req.get("host", "127.0.0.1"), port=int(req.get("port", 0)),
                    link=req.get("link"),
                )
            elif op == "set":
                proxy.set_policy(req["link"], req.get("mode", PASS), req.get("delay_ms", 0),
                                 req.get("jitter_ms", 0), req.get("loss_pct", 0))
                reply = {"ok": True, "link": req["link"]}
            elif op == "set_pids":
                # Backend sends {role: pid}. Classification reads the source port of that pid.
                proxy.pid_roles = {int(pid): str(role) for role, pid in req.get("pids", {}).items()}
                proxy._port_roles_at = 0.0
                reply = {"ok": True, "pids": len(proxy.pid_roles)}
            elif op == "list":
                reply = {"ok": True, **proxy.snapshot()}
            elif op == "stop":
                reply = {"ok": True}
            else:
                reply = {"ok": False, "error": f"unknown op {op}"}
        except (KeyError, ValueError, TypeError, OSError) as exc:
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        writer.write(json.dumps(reply).encode() + b"\n")
        await writer.drain()
        if req.get("op") == "stop" and reply.get("ok"):
            stop.set()
    except (OSError, ConnectionError):
        return
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


async def serve(control_path: str) -> None:
    proxy = Proxy()
    stop = asyncio.Event()
    if os.path.exists(control_path):
        os.unlink(control_path)

    async def _on_control(reader, writer):
        await _control(proxy, reader, writer, stop)

    server = await asyncio.start_unix_server(_on_control, control_path)
    try:
        await stop.wait()
    finally:
        server.close()
        with contextlib.suppress(Exception):
            await server.wait_closed()
        await proxy.close()
        with contextlib.suppress(OSError):
            os.unlink(control_path)


def call(control_path: str, payload: dict, timeout: float = 5.0) -> dict:
    """Send one control command. Used by the local backend and tests."""
    import socket
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(control_path)
        sock.sendall(json.dumps(payload).encode() + b"\n")
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
        if not buf:
            raise OSError("fault proxy closed the control connection")
        return json.loads(buf.decode())
    finally:
        sock.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, help="UNIX socket path for the control API")
    args = parser.parse_args(argv)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    task = loop.create_task(serve(args.control))

    def _stop(*_args):
        if not task.done():
            # Unblock serve() even if no client sent "stop".
            for sock in list(getattr(task, "_socks", ())):
                sock.close()
            task.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, task.cancel)
    try:
        loop.run_until_complete(task)
    except asyncio.CancelledError:
        pass
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


if __name__ == "__main__":
    main()
