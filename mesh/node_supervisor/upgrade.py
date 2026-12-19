"""Authenticated learner/owner upgrade agent and native replacement seam.

With an AuthenticatedUpgradeSource and native hooks, step rechecks the signed
order, committed clock, package interval, capacity floor and exact I/E transfer.
It durably retains the original order, native safe-point bytes, progress and
actual counters before an idempotent replacement. Recovery queries that same
replacement identity. The legacy source-less learner API remains fixture-only;
source-less owners refuse. backendmount still owes the real supervisor caller.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from mesh.control import txn as T
from mesh.node_supervisor.status_codes import ConfigError
from mesh.node_supervisor.supervisor import _read_progress, _refuse_handoff_secrets
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D

# Re-export so a caller can catch the supervisor's exception by this name.
__all__ = ["ConfigError", "UpgradeAgent", "read_journal"]


@dataclass(frozen=True)
class NativeSafePoint:
    state: bytes
    progress: int
    actual_tokens: int


def _uint(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= 1 << 64:
        raise DynError(D.RECORD_REJECTED, f"{name} must be a uint")
    return value


def _digest(value) -> bytes:
    if not isinstance(value, (bytes, bytearray)) or len(value) != 32:
        raise DynError(D.RECORD_REJECTED, "package digest must be 32 bytes")
    return bytes(value)


def _durable_restart(path: Path, digest_hex: str) -> dict | None:
    """The on-disk snapshot when it already lists ``digest_hex``."""
    try:
        saved, _end = read_journal(path)
    except DynError:
        return None
    if isinstance(saved, dict) and digest_hex in list(saved.get("restarted_digests") or []):
        return saved
    return None


def read_journal(path: Path) -> tuple[dict | None, int]:
    """Latest complete schema-1 snapshot and the byte end of that snapshot.

    A torn tail is ignored. An empty or non-array file is ``RECORD_REJECTED``.
    """
    if not path.exists():
        return None, 0
    text = path.read_bytes().decode("ascii", errors="replace")
    if not text.startswith("["):
        raise DynError(D.RECORD_REJECTED, "invalid upgrade state journal")
    decoder = json.JSONDecoder()
    pos, end, latest = 1, 1, None
    while True:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos < len(text) and text[pos] == ",":
            pos += 1
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] == "]":
            break
        try:
            value, pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            break
        if not isinstance(value, dict) or value.get("schema") != 1:
            raise DynError(D.RECORD_REJECTED, "unsupported upgrade state snapshot")
        latest, end = value, pos
    if latest is None:
        raise DynError(D.RECORD_REJECTED, "upgrade state has no complete snapshot")
    return latest, end


class UpgradeAgent:
    """One learner. ``step`` pulls, waits for the progress boundary, then restarts.

    ``role='owner'`` returns ``REFUSED_STATE`` and does not write a restart
    snapshot. ``packages()`` is ``digest -> valid_from_token``. ``pull(digest)``
    returns the package bytes. ``restart(argv, env)`` is the supervisor's
    process replacement; this agent does not exec.
    """

    def __init__(
        self,
        *,
        node_id: str,
        role: str,
        journal: Path,
        volume: Path,
        rank_count: int,
        pull,
        packages,
        clock,
        restart,
        argv: tuple[str, ...] = (),
        env: dict | None = None,
        secrets: tuple[bytes, ...] = (),
        source=None,
        hooks=None,
    ):
        if not isinstance(node_id, str) or not node_id:
            raise DynError(D.RECORD_REJECTED, "node_id must be a nonempty string")
        if role not in ("learner", "owner"):
            raise DynError(D.RECORD_REJECTED, "role must be learner or owner")
        self.node_id = node_id
        self.role = role
        self.path = Path(journal)
        self.volume = Path(volume)
        self.rank_count = _uint(rank_count, "rank_count")
        if role == "learner" and self.rank_count < 1:
            raise DynError(D.RECORD_REJECTED, "rank_count must be >= 1")
        self._pull = pull
        self.packages = packages
        self.clock = clock
        self._restart = restart
        self.argv = tuple(argv)
        self.env = dict(env or {})
        self.secrets = tuple(secrets)
        self._staged: bytes | None = None
        self.restarts = 0
        self.source, self.hooks = source, hooks
        if (source is None) != (hooks is None):
            raise DynError(D.RETRY_UNAVAILABLE, "authenticated source and native hooks are a pair")
        if role == "owner" and source is None:
            # No journal phase that restarts. The owner wave is refused.
            self.state = None
            return
        saved, _end = read_journal(self.path)
        if saved is not None:
            if saved.get("node_id") != node_id or saved.get("role") != role:
                raise DynError(D.REFUSED_STATE, "upgrade journal belongs to another node")
            self.state = saved
            if source is not None:
                source._clock_floor = max(source._clock_floor, saved.get("clock_floor", 0))
                if saved.get("order"):
                    source._order = bytes.fromhex(saved["order"])
                if hasattr(source, "_seen"):
                    source._seen = {int(k): tuple(v) for k, v in saved.get("source_seen", {}).items()}
        else:
            self.state = {
                "schema": 1,
                "node_id": node_id,
                "role": role,
                "phase": "idle",
                "digest": "",
                "boundary_token": 0,
                "restarted_digests": [],
            }
            self._save()

    def consume(self) -> T.Outcome:
        """Called at a native safe point. Delivery is reauthenticated every time.

        replace/query use order_id as a durable idempotency key. A lost launch
        reply is queried on restart; an unavailable query never means absent.
        Snapshot bytes belong to the native backend, and are passed unchanged.
        """
        if self.source is None or self.hooks is None:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail="native upgrade mount unavailable")
        observation = self.source.observe()
        if observation is None:
            return T.Outcome(D.HEAD_STALE, detail="authenticated upgrade delivery absent")
        floor = getattr(self.source, "_clock_floor", 0)
        if floor < self.state.get("clock_floor", 0):
            return T.Outcome(D.HEAD_STALE, detail="committed clock regressed after restart")
        if floor != self.state.get("clock_floor", 0):
            self.state["clock_floor"] = floor
            self._save()
        if hasattr(self.source, "_seen"):
            self.state["source_seen"] = {str(k): list(v) for k, v in self.source._seen.items()}
            self._save()
        from mesh.control.controls import ORDER
        order = ORDER.decode(observation.order_bytes)
        if order["participant_id"] != self.node_id:
            return T.Outcome(D.REFUSED_BINDING, detail="upgrade agent belongs to another participant")
        digest = order["upgrade"]["target_digest"]
        boundary = order["upgrade"]["boundary_token"]
        raw = observation.order_bytes.hex()
        prior = self.state.get("order", "")
        if prior and prior != raw:
            old = ORDER.decode(bytes.fromhex(prior))
            if order["order_seq"] <= old["order_seq"]:
                return T.Outcome(D.REFUSED_PREDECESSOR, detail="upgrade order regressed")
            if self.state["phase"] not in ("ready", "cancelled", "rollback_required"):
                return T.Outcome(D.REFUSED_STATE, detail="cancel pending order before a successor")
        if prior != raw:
            self.state.update(order=raw, phase="ordered", snapshot="", digest=digest.hex(),
                              boundary_token=boundary, cancelled=False)
            self._save()
        if self.state.get("cancelled"):
            return T.Outcome(D.REFUSED_STATE, detail=self.state["phase"])
        if self.state["phase"] == "ready":
            return T.Outcome(D.OK, detail="already ready")
        if observation.held_blocks:
            if self.state["phase"] in ("launch_pending", "launched"):
                return T.Outcome(D.REFUSED_STATE, detail="held blocks returned after launch intent")
            outcome = self.hooks.drain(order, observation.held_blocks)
            if not outcome.ok:
                return outcome
            self.state["phase"] = "draining"
            self._save()
            return T.Outcome(D.OK, detail="draining")
        if not observation.complete:
            return T.Outcome(D.REFUSED_RECEIPT, detail="exact drain incomplete")
        target = self.volume / "packages" / digest.hex()
        if not target.exists():
            try:
                body = self._pull(digest)
            except (OSError, TimeoutError, KeyError):
                return T.Outcome(D.RETRY_UNAVAILABLE, detail="package bytes unavailable")
            if not isinstance(body, bytes) or hashlib.sha256(body).digest() != digest:
                return T.Outcome(D.REFUSED_DIGEST, detail="package trust failed")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(body)
                stream.flush()
                os.fsync(stream.fileno())
            fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        if hashlib.sha256(target.read_bytes()).digest() != digest:
            return T.Outcome(D.REFUSED_DIGEST, detail="staged package changed")
        if self.state["phase"] not in ("launch_pending", "launched"):
            if self.rank_count != 1:
                return T.Outcome(D.REFUSED_STATE, detail="native replacement requires one rank")
            snapshot = self.hooks.snapshot(order)
            if (type(snapshot) is not NativeSafePoint or not isinstance(snapshot.state, bytes)
                    or not snapshot.state or type(snapshot.progress) is not int
                    or type(snapshot.actual_tokens) is not int or snapshot.actual_tokens < 0
                    or snapshot.progress < boundary):
                return T.Outcome(D.REFUSED_STATE, detail="native exact snapshot unavailable")
            self.state.update(snapshot=snapshot.state.hex(), progress=snapshot.progress,
                              actual_tokens=snapshot.actual_tokens, phase="launch_pending")
            self._save()
        argv, env = self._command(digest)
        _refuse_handoff_secrets(argv, env, self.secrets)
        # Revalidate policy, clock, ownership and original expiry immediately
        # before crossing the process boundary, including a recovered intent.
        fresh = self.source.observe()
        if (fresh is None or fresh.order_bytes != observation.order_bytes or not fresh.complete):
            return T.Outcome(D.HEAD_STALE, detail="upgrade authority changed before replacement")
        status = self.hooks.query(order["order_id"])
        if status is None:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail="replacement outcome unavailable")
        if status == "absent":
            if self.state["phase"] == "launched":
                return T.Outcome(D.RETRY_UNAVAILABLE, detail="launched replacement disappeared")
            self.hooks.replace(order["order_id"], argv, env, target, bytes.fromhex(self.state["snapshot"]))
            self.state["phase"] = "launched"
            self._save()
            self.restarts += 1
            return T.Outcome(D.OK, detail="launched")
        if status != "running":
            return T.Outcome(D.RETRY_UNAVAILABLE, detail="replacement unhealthy or ambiguous")
        ready = self.hooks.ready(order, bytes.fromhex(self.state["snapshot"]))
        if (not isinstance(ready, dict) or ready.get("digest") != digest
                or ready.get("state_digest") != hashlib.sha256(bytes.fromhex(self.state["snapshot"])).digest()
                or type(ready.get("progress")) is not int or ready["progress"] < self.state["progress"]
                or type(ready.get("actual_tokens")) is not int or ready["actual_tokens"] < self.state["actual_tokens"]
                or type(ready.get("incarnation")) is not int or ready["incarnation"] <= order["incarnation"]
                or ready.get("rejoined") is not True or ready.get("healthy") is not True):
            return T.Outcome(D.RETRY_UNAVAILABLE, detail="replacement rejoin/progress not ready")
        self.state["phase"] = "ready"
        self._save()
        return T.Outcome(D.OK, detail="ready")

    def cancel(self) -> T.Outcome:
        """Persist cancellation; reversal requires a new authenticated order."""
        if self.source is None:
            return T.Outcome(D.RETRY_UNAVAILABLE, detail="authenticated upgrade mount unavailable")
        launched = self.state["phase"] in ("launch_pending", "launched", "ready", "rollback_required")
        self.state.update(cancelled=True, phase="rollback_required" if launched else "cancelled")
        self._save()
        return T.Outcome(D.OK, detail=self.state["phase"])

    def pull(self, digest: bytes) -> T.Outcome:
        """Verify membership, ``valid_from``, and ``sha256(bytes) == digest``."""
        if self.role == "owner":
            return T.Outcome(D.REFUSED_STATE, detail="owner wave is not in the learner arm")
        digest = _digest(digest)
        table = self.packages()
        if digest not in table:
            return T.Outcome(D.PACKAGE_DIGEST_UNKNOWN, detail="digest is outside the package set")
        if int(self.clock()) < int(table[digest]):
            return T.Outcome(D.PACKAGE_NOT_YET_VALID, detail="valid_from_token")
        body = self._pull(digest)
        if not isinstance(body, (bytes, bytearray)) or hashlib.sha256(body).digest() != digest:
            return T.Outcome(D.REFUSED_DIGEST, detail="pulled bytes do not match the digest")
        self._staged = digest
        target = self.volume / "packages" / digest.hex()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(bytes(body))
        self.state["phase"] = "staged"
        self.state["digest"] = digest.hex()
        self._save()
        return T.Outcome(D.OK, detail="staged")

    def step(self, digest: bytes | None = None, boundary_token: int | None = None) -> T.Outcome:
        """Restart only when every rank marker is at least ``boundary_token``.

        A digest already listed in the journal is not restarted again.
        ``ConfigError`` from the secret check propagates and the restart
        callback is not called.

        [DECISION] The snapshot that lists the digest is fsynced before the
        callback. A torn tail after the callback used to drop that mark and
        the next agent restarted the same digest again. A failed save does
        not call the callback. If the durable snapshot already lists the
        digest, that mark is kept and the callback still does not run.
        """
        if self.source is not None:
            if digest is not None or boundary_token is not None:
                from mesh.control.controls import ORDER
                hint = self.source.controls.pulled_order()
                if hint is None:
                    return T.Outcome(D.HEAD_STALE, detail="upgrade delivery unavailable")
                body = ORDER.decode(hint[1])["upgrade"]
                if digest != body["target_digest"] or boundary_token != body["boundary_token"]:
                    return T.Outcome(D.REFUSED_BINDING, detail="step differs from authenticated order")
            return self.consume()
        if self.role == "owner":
            return T.Outcome(D.REFUSED_STATE, detail="owner wave is not in the learner arm")
        digest = _digest(digest)
        boundary = _uint(boundary_token, "boundary_token")
        done = list(self.state.get("restarted_digests") or [])
        if digest.hex() in done:
            return T.Outcome(D.OK, detail="already restarted")
        if self._staged != digest:
            pulled = self.pull(digest)
            if not pulled.ok:
                return pulled
        table = self.packages()
        if digest not in table:
            return T.Outcome(D.PACKAGE_DIGEST_UNKNOWN, detail="staged digest left the package set")
        if int(self.clock()) < int(table[digest]):
            return T.Outcome(D.PACKAGE_NOT_YET_VALID, detail="valid_from_token")
        markers = [
            _read_progress(self.volume / "ranks" / f"rank{rank}.progress")
            for rank in range(self.rank_count)
        ]
        if any(mark is None or mark < boundary for mark in markers):
            self.state["phase"] = "drained"
            self.state["digest"] = digest.hex()
            self.state["boundary_token"] = boundary
            self._save()
            return T.Outcome(D.OK, detail="boundary")
        argv, env = self._command(digest)
        _refuse_handoff_secrets(argv, env, self.secrets)
        previous = dict(self.state)
        done.append(digest.hex())
        self.state["restarted_digests"] = done
        self.state["phase"] = "restarted"
        self.state["digest"] = digest.hex()
        self.state["boundary_token"] = boundary
        try:
            self._save()
        except Exception:
            saved = _durable_restart(self.path, digest.hex())
            self.state = saved if saved is not None else previous
            raise
        self._restart(argv, env)
        self.restarts += 1
        return T.Outcome(D.OK, detail="restarted")

    def _command(self, digest: bytes) -> tuple[list[str], dict[str, str]]:
        argv = [str(part) for part in self.argv]
        argv.append("--package-digest")
        argv.append(digest.hex())
        env = {str(key): str(value) for key, value in self.env.items()}
        env["MESH_PACKAGE_DIGEST"] = digest.hex()
        return argv, env

    def _save(self) -> None:
        try:
            self._append_snapshot()
        except Exception:
            # Never keep an uncommitted launch/ready phase in memory. A retry
            # must resume from the last complete fsynced journal identity.
            saved, _ = read_journal(self.path)
            if saved is not None:
                self.state = saved
            raise

    def _append_snapshot(self) -> None:
        payload = json.dumps(self.state, sort_keys=True, allow_nan=False).encode("ascii")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            _saved, end = read_journal(self.path)
            with self.path.open("r+b") as stream:
                size = stream.seek(0, os.SEEK_END)
                stream.seek(end)
                stream.write(b" " * (size - end))
                stream.write(b",\n" + payload + b"\n]")
                stream.flush()
                os.fsync(stream.fileno())
            return
        with self.path.open("xb") as stream:
            stream.write(b"[\n" + payload + b"\n]")
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


from mesh.runtime.fleet_drain import FleetDrainProvider  # shared exact I/E verifier


class AuthenticatedUpgradeSource(FleetDrainProvider):
    """Upgrade delivery with the existing full held-block/exact-transfer reader.

    Inherits DONE/READY, all twelve state components and two-domain receipt
    readback. A moved ownership row alone never permits process replacement.
    """
    def __init__(self, *args, current_digest, **kwargs):
        super().__init__(*args, **kwargs)
        from mesh.control.services.rollout import RolloutLimits
        self.limits = RolloutLimits.from_run_object(self.run)
        self.current_digest = current_digest
        self._clock_floor = 0

    def _select(self, cut):
        from mesh.control.controls import ORDER, PARTICIPANT_TERM
        from mesh.control import schema as S
        from mesh.runtime.committed_reads import require
        from mesh.wire import cbor
        hint = self.controls.pulled_order()
        require(hint is not None, D.HEAD_STALE, "upgrade order withdrawn")
        run_id, raw = hint
        row = ORDER.decode(raw)
        require(row["v"] == 2 and row["action"] == "upgrade" and run_id == self.binding["run_id"]
                and S.binding_of(row) == self.binding, D.REFUSED_BINDING)
        pt = cut.record("members", "pterm/" + self.pid, PARTICIPANT_TERM).value
        require((pt["participant_id"], pt["incarnation"], pt["status"]) == (self.pid, self.inc, "live")
                and (row["participant_id"], row["incarnation"], row["participant_term"]) ==
                    (self.pid, self.inc, pt["participant_term"]), D.REFUSED_TERM)
        policy = cut.policy().value
        orders = cbor.decode(cut.blob(policy["orders_cid"]))
        cbor.check_iarray(orders, ("participant_id",))
        require([ORDER.encode(o) for o in orders if o.get("participant_id") == self.pid] == [raw],
                D.REFUSED_BINDING, "upgrade is outside the committed order closure")
        require(self.clock_ms() < row["expiry_unix_ms"], D.REFUSED_DEADLINE)
        require(policy["run_status"] != "CLOSED", D.REFUSED_POLICY)
        self._capacity(cut)
        sample = cut.clock_source()
        clock = sample["served"]
        target, current = row["upgrade"]["target_digest"], self.current_digest()
        require(target not in policy["packages_revoked"] and current not in policy["packages_revoked"],
                D.PACKAGE_REVOKED)
        S.validate_rollout_effect(row["upgrade"], run_object=self.run, policy=policy,
            committed_clock=clock, previous_clock=self._clock_floor, current_digest=current, target_digest=target)
        if self._order is not None and self._order != raw:
            old = ORDER.decode(self._order)
            require(row["order_seq"] > old["order_seq"], D.REFUSED_PREDECESSOR)
            # Preserve exact outgoing transfer obligations across rollback orders.
        cut._check_current()
        self._clock_floor = clock
        return raw

    def _capacity(self, cut):
        from mesh.control import members as M
        from mesh.runtime.committed_reads import require
        from mesh.runtime.owner_assignment import OWN_ROW
        owners = set()
        for block in range(self.run["geometry"]["B"]):
            own = OWN_ROW.decode(cut.ownership(block).raw)
            pid = own["holder_pid"]
            if own["state"] != "ACTIVE" or pid == self.pid or pid in owners:
                continue
            participant = cut.current_participant(pid).value
            session = cut.record("members", "sess/" + pid, M.SESSION_RECORD).value
            if (participant["status"] == "live" and participant["owner_eligibility"]
                    and participant["incarnation"] == session["incarnation"] == own["holder_inc"]
                    and session["training_entitled"] and session["fresh_until"] > self.clock_ms()
                    and not any(k[0] in ("members", "ownership") and k[2] == f"fence/{pid}/{own['holder_inc']}"
                                for k in cut._rows)):
                owners.add(pid)
        require(len(owners) >= self.limits.m_min + self.limits.reserve, D.REFUSED_LIMIT,
                "upgrade removal violates m_min + reserve")


def hardware_argv(role, package_sha256):
    """Device-free adapter; the receiving backend must bind the native command."""
    if role not in ("learner", "owner") or not isinstance(package_sha256, str):
        raise ValueError("exact role and package sha256 required")
    try:
        digest = bytes.fromhex(package_sha256)
    except ValueError:
        raise ValueError("package_sha256 must be lowercase hex64") from None
    if len(digest) != 32 or digest.hex() != package_sha256:
        raise ValueError("package_sha256 must be lowercase hex64")
    import sys
    return [sys.executable, "-m", "mesh.node_supervisor.upgrade", "--role", role,
            "--package-sha256", package_sha256]


def main(argv=None):
    """Fail closed until backendmount supplies its authenticated IPC adapter."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", required=True, choices=("learner", "owner"))
    parser.add_argument("--package-sha256", required=True)
    args = parser.parse_args(argv)
    hardware_argv(args.role, args.package_sha256)
    print('{"status":"RETRY_UNAVAILABLE","acceptance_pass":false,"reason":"native supervisor IPC mount unavailable"}')
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
