"""Participant session: trust anchors, head keeping, relay pool, heartbeats, verified TrainerViews.

Runs inside the node supervisor process (never in a rank). Nothing here reads
etcd: authority comes only from signed bytes (the root, the control-service key,
relay node keys) and from CIDs inside an accepted head (B3.3.2, C-RC2-18).
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from pathlib import Path
from typing import Callable

from mesh.control import controls as H
from mesh.control import members as M
from mesh.control import schema as S
from mesh.control.genesis import verify_bootstrap_authority
from mesh.control.heads import Accepted, HeadAcceptor
from mesh.control.txn import Refuse
from mesh.discovery.selection import ProbeBudget, ProbeSample, RelaySelector
from mesh.identity import certificates as C
from mesh.identity.signing import RpcSigner
from mesh.node_supervisor.status_codes import (
    ConfigError,
    FirstContactError,
    FirstContactStatus,
)
from mesh.participant.rpc import (
    PROTOCOL_VERSION,
    DynRpcClient,
    RpcReply,
    TransportFailure,
    multiaddr_hostport,
    pull_view_body,
)
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus

log = logging.getLogger("mesh.participant")

HEAD_FLOOR_FILE = "head_floor.json"
PARTICIPANT_FLOOR_FILE = "participant_floor.json"

# Completed RPCs whose status means "this relay could not do it now": the same signed
# bytes may go to another relay (B6.3 retry rule, C-RC2-18 forwarding).
RETRYABLE = frozenset({
    DynStatus.RETRY_NOT_LEADER, DynStatus.RETRY_UNAVAILABLE, DynStatus.REFUSED_DEADLINE,
    DynStatus.UNKNOWN_COMMIT, DynStatus.PENDING, DynStatus.RELAY_BUSY,
})


def _wall_ms() -> int:
    return time.time_ns() // 1_000_000


def atomic_write(path: Path, data: bytes) -> None:
    """Private file, written atomically: tmp, fsync, rename, fsync directory."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    _replace_synced_file(path, data)
    _sync_directory(path.parent)


def _replace_synced_file(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _sync_directory(directory: Path) -> None:
    dfd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def retain_join_evidence(directory: Path,request: bytes,reply: bytes) -> None:
    """Retain original signed bytes after verified Join; never store the token.

    Evidence IO cannot change an already committed Join/RPC outcome. A missing
    or partial pair keeps qualification incomplete at the independent reader.
    """
    try:
        atomic_write(directory/'join-request.cbor',request)
        atomic_write(directory/'join-reply.cbor',reply)
    except OSError:
        log.exception('CPU causal Join retention failed')


# ---------------------------------------------------------------------------- participant floor (B3.5.2)


def read_participant_floor(path: Path, run_genesis_id: str) -> int:
    """The launch generation of this node's last successful Join for this run, or 0.

    [DECISION] B3.5.2 ``expected_participant_floor`` is the launch generation the
    client last observed. B persists no such value, so L1 keeps
    ``<volume>/dyn/participant_floor.json`` = ``{run_genesis_id: launch_generation}``.
    A missing file is "no JoinOutcome yet" (0). An unreadable file fails closed.
    """
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return 0
    except (OSError, ValueError) as exc:
        raise FirstContactError(FirstContactStatus.SEQ_STATE_LOST, f"participant floor unreadable: {exc}") from None
    value = data.get(run_genesis_id, 0) if isinstance(data, dict) else None
    if type(value) is not int or value < 0:
        raise FirstContactError(FirstContactStatus.SEQ_STATE_LOST, "participant floor malformed")
    return value


def write_participant_floor(path: Path, run_genesis_id: str, launch_generation: int) -> None:
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            data = {}
    except (FileNotFoundError, ValueError):
        data = {}
    data[run_genesis_id] = int(launch_generation)
    atomic_write(path, json.dumps(data, sort_keys=True).encode())


# ---------------------------------------------------------------------------- trust anchors


def read_image_root(directory: Path) -> bytes:
    """The image root: ``<PARALLAX_TRUST_DIR>/root.pub`` (32 raw bytes), the one location D's
    supervisor and the pxp2p ``--root-pub`` argument also use (D ranks.IMAGE_TRUST_DIR)."""
    tdir = Path(directory)
    pin = os.environ.get("PARALLAX_TRUST_ROOT_SHA256", "").strip().lower()
    try:
        from mesh.control import production_policy as _PP
        cg_ver = _PP.peek_cluster_genesis_version(tdir)
    except Exception:
        cg_ver = None
    if not pin and cg_ver is not None and (cg_ver >= 3 or cg_ver < 0):
        raise ConfigError(
            f"REFUSED_MISSING_PINNED_ROOT_KEY: trust directory {tdir} contains a version 3 (or invalid) "
            "cluster-genesis.cbor; learner requires pinned PARALLAX_TRUST_ROOT_SHA256 from the join bundle"
        )
    try:
        root = (tdir / "root.pub").read_bytes()
    except OSError as exc:
        raise ConfigError(f"image root unreadable in {directory}: {type(exc).__name__}") from None
    if len(root) != 32:
        raise ConfigError("root.pub must be 32 raw bytes")
    if pin:
        import hashlib as _hashlib
        if len(pin) != 64 or _hashlib.sha256(root).hexdigest() != pin:
            raise ConfigError(
                f"REFUSED_UNTRUSTED_ROOT_KEY_PIN: {tdir / 'root.pub'} does not match pinned PARALLAX_TRUST_ROOT_SHA256"
            )
    return root


@dataclass(frozen=True)
class TrustAnchors:
    """Image root + the root-signed ClusterGenesis and ControlServiceCert it names (B2.1, SP-14).

    Round 6: the root comes from the image (``read_image_root``); ClusterGenesis and the
    ControlServiceCert come from the sidecar's adopted bundle (X2 ``fetch_trust_anchors``),
    whose transport is not trusted: both are verified here under the image root
    (``verify_bootstrap_authority``).
    """

    root_pubkey: bytes
    cluster_genesis_env: bytes
    control_service_cert_env: bytes
    genesis: dict
    control_pubkey: bytes

    @property
    def binding(self) -> dict:
        return S.binding_of(self.genesis)

    @classmethod
    def from_envelopes(cls, root: bytes, cluster_genesis_env: bytes, control_service_cert_env: bytes, *,
                       now_ms: int, successions: tuple = ()) -> "TrustAnchors":
        if successions:
            # [DECISION] S1 has no LineageSuccession (T-54 is S3/S4); a non-empty chain is not adopted.
            raise FirstContactError(FirstContactStatus.RECORD_REJECTED, "lineage successions are not Stage 1")
        try:
            genesis, control = verify_bootstrap_authority(root_pubkey=root, cluster_genesis_env=cluster_genesis_env,
                                                          control_service_cert_env=control_service_cert_env,
                                                          now_ms=now_ms)
        except (DynError, Refuse) as exc:
            raise FirstContactError(FirstContactStatus.CERT_INVALID,
                                    f"bootstrap authority: {exc.status.name}") from None
        return cls(root, cluster_genesis_env, control_service_cert_env, genesis, control)

    @classmethod
    def from_discovery(cls, root: bytes, discovery, *, now_ms: int, bounded=None) -> "TrustAnchors":
        fetch = discovery.fetch_trust_anchors
        anchors = bounded(fetch) if bounded is not None else fetch()
        return cls.from_envelopes(root, anchors["cluster_genesis"], anchors["control_service_cert"],
                                  now_ms=now_ms, successions=tuple(anchors.get("successions", ())))


class ParticipantTrust:
    """A1 ``Trust`` over one B TrustStore (image root + this head's CRL)."""

    def __init__(self, store: C.TrustStore, anchors: TrustAnchors, fetch: Callable[[bytes], bytes | None]):
        self.store, self.anchors, self.fetch = store, anchors, fetch

    def control_service_key(self, lineage_id: str, kid: bytes) -> bytes | None:
        try:
            return self.store.control_service_key(lineage_id, kid)
        except DynError:
            return None

    def genesis(self, run_genesis_id: str) -> dict | None:
        return self.anchors.genesis if run_genesis_id == self.anchors.genesis["run_genesis_id"] else None

    def succession_path(self, from_lineage: str, to_lineage: str) -> list[dict] | None:
        # [DECISION] Stage 1 has no LineageSuccession (T-54 is S3/S4): only the genesis lineage links.
        return [] if from_lineage == to_lineage else None

    def relay_operators(self, relay_set: dict) -> dict[bytes, str]:
        out: dict[bytes, str] = {}
        for row in relay_set["entries"]:
            role_data = None
            secondary_roles: list[bytes] = []
            for cid in row["certificates"]:
                data = self.fetch(cid)
                if data is None or ids.cid(data) != cid:
                    raise DynError(DynStatus.CERT_INVALID, "relay certificate missing from the closure")
                if cid == row["role_cert_cid"]:
                    role_data = data
                    continue
                opened_body = envelope.open_envelope(data, max_size=8192).get("_body")
                if isinstance(opened_body, dict) and isinstance(opened_body.get("role"), str):
                    secondary_roles.append(data)
                    continue
                self.store.add_operator(data)
            if role_data is None:
                raise DynError(DynStatus.CERT_INVALID, "relay role certificate missing")
            node_pub = ids.pubkey_from_peer_id(row["peer_id"])
            role = self.store.verify_role(role_data, node_pubkey=node_pub,
                                          handshake_peer_id=row["peer_id"], role="relay")
            if role.body["operator_id"] != row["operator_id"]:
                raise DynError(DynStatus.CERT_INVALID, "relay operator differs from its RoleCert")
            for sec_raw in secondary_roles:
                sec_role = envelope.open_envelope(sec_raw, max_size=8192)["_body"].get("role")
                sec_ver = self.store.verify_role(sec_raw, node_pubkey=node_pub,
                                                 handshake_peer_id=row["peer_id"], role=sec_role)
                if sec_ver.body["operator_id"] != row["operator_id"]:
                    raise DynError(DynStatus.CERT_INVALID, "relay secondary role operator differs from RelayRecord")
            out[row["peer_id"]] = row["operator_id"]
        return out


def crl_trust(anchors: TrustAnchors, baseline: tuple[bytes, int] | None, crl_env: bytes, head_time_ms: int, *,
              clock: Callable[[], int], max_skew_ms: int) -> C.TrustStore:
    """A TrustStore holding ``crl_env`` after B's successor check against ``baseline``.

    ``baseline`` is (CRL envelope, citing head time) of the last accepted head. B's
    C-RC2-21 ``install_crl`` accepts any greater seq that keeps every revocation and
    refuses a lower seq (SEQ_REGRESSION) or a same-seq conflict (RECORD_REJECTED).
    """
    store = C.TrustStore([anchors.root_pubkey], binding=anchors.binding, clock=clock, max_skew_ms=max_skew_ms)
    store.add_control_service(anchors.control_service_cert_env)
    if baseline is not None:
        store.install_crl(baseline[0], head_time_unix_ms=baseline[1])
    store.install_crl(crl_env, head_time_unix_ms=head_time_ms)
    return store


# ---------------------------------------------------------------------------- bounded remote calls

REMOTE_CAP_S = 10.0     # B4.5 per-dial bound


def run_bounded(fn: Callable[[], object], *, timeout_s: float, cancel: threading.Event | None):
    """Run ``fn`` on a daemon thread; give up at ``timeout_s`` or when ``cancel`` is set.

    [DECISION] An HTTP call cannot be interrupted from outside, so the caller stops
    waiting instead (RETRY_UNAVAILABLE); the abandoned call ends at its own client
    timeout (<= REMOTE_CAP_S). gRPC calls are cancelled for real (rpc.DynRpcClient).
    """
    if timeout_s <= 0:
        raise DynError(DynStatus.RETRY_UNAVAILABLE, "deadline reached")
    if cancel is not None and cancel.is_set():
        raise DynError(DynStatus.RETRY_UNAVAILABLE, "cancelled")
    box: dict = {}
    done = threading.Event()

    def work() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread
            box["error"] = exc
        finally:
            done.set()

    end = time.monotonic() + timeout_s
    threading.Thread(target=work, name="parallax-bounded", daemon=True).start()
    while not done.wait(0.02):
        if cancel is not None and cancel.is_set():
            raise DynError(DynStatus.RETRY_UNAVAILABLE, "cancelled")
        if time.monotonic() >= end:
            raise DynError(DynStatus.RETRY_UNAVAILABLE, "timed out")
    # A completed callback can make wait() return true without entering the
    # loop body, including after cancellation or a descheduled waiter's end.
    # Thread startup and reply delivery spend the SAME original allocation.
    if cancel is not None and cancel.is_set():
        raise DynError(DynStatus.RETRY_UNAVAILABLE, "cancelled")
    if time.monotonic() >= end:
        raise DynError(DynStatus.RETRY_UNAVAILABLE, "timed out")
    if "error" in box:
        raise box["error"]
    return box["result"]


# ---------------------------------------------------------------------------- closure store


class ClosureStore:
    """Content-addressed blobs of accepted head closures under ``<volume>/dyn/closure``.

    The session writes (head envelopes, CRLs, every closure blob it verified); ranks and
    restarts read. Every read is CID-checked; a corrupt file is never returned.
    """

    def __init__(self, directory: Path, *, writable: bool = True):
        self.directory = Path(directory)
        self.writable = writable
        if writable:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)

    def get(self, cid: bytes) -> bytes | None:
        if not ids.is_cid(cid):
            return None
        path = self.directory / cid.hex()
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if ids.cid(data) != cid:
            if self.writable:
                path.unlink(missing_ok=True)
            log.error("ALARM: corrupted closure blob %s", cid.hex())
            return None
        return data

    def put(self, cid: bytes, data: bytes) -> None:
        if self._replace_blob(cid, data):
            _sync_directory(self.directory)

    def _replace_blob(self, cid: bytes, data: bytes) -> bool:
        if not self.writable:
            raise DynError(DynStatus.ROLE_DENIED, "read-only closure store")
        if ids.cid(data) != cid:
            raise DynError(DynStatus.RECORD_REJECTED, "blob CID mismatch")
        if self.get(cid) is not None:
            return False
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        _replace_synced_file(self.directory / cid.hex(), data)
        return True

    @contextmanager
    def prepare_blobs(self):
        # Every new immutable file is fsynced before rename. Commit all names
        # before returning to the adopter, including names left by a failed
        # directory barrier on an earlier attempt.
        try:
            yield self._replace_blob
        finally:
            if self.writable:
                _sync_directory(self.directory)

    def retain(self, keep: set[bytes]) -> None:
        names = {c.hex() for c in keep}
        for path in self.directory.iterdir():
            if not path.name.startswith(".") and path.name not in names:
                path.unlink(missing_ok=True)


CLOSURE_DIR = "closure"
KEEP_HEADS = 8


# ---------------------------------------------------------------------------- head keeper (B4.6)


class HeadKeeper:
    """B4.6 head adoption and reuse through A1's HeadAcceptor.

    * The floor (A1 file) and the CRL checkpoint survive restarts: the floor head
      envelope and its CRL are content-addressed in the closure store BEFORE the floor
      can move, so restore reads them back by the floor's head CID and re-verifies
      (P1-5). A floor whose head or CRL cannot be recovered fails closed.
    * ``current()`` re-checks freshness, live signer authority and A1 disqualification
      on every reuse (P1-2); ``adopt()`` re-syncs with A1 after every refusal.
    * Remote calls are bounded by ``deadline`` (monotonic) and ``cancel`` (P1-4).
    """

    def __init__(self, anchors: TrustAnchors, discovery, *, floor_path: Path | None, store: ClosureStore,
                 clock: Callable[[], int] = _wall_ms, t_stale_ms: int = 60_000, max_skew_ms: int = 5_000,
                 remote: bool = True, supported_run_versions=(1,)):
        self.anchors = anchors
        self.discovery = discovery
        self.store = store
        self.clock = clock
        self.t_stale_ms = t_stale_ms
        self.max_skew_ms = max_skew_ms
        self.remote = remote
        self.cancel: threading.Event | None = None
        self.deadline: float | None = None
        self._fetch_remote = discovery.head_fetcher()
        self._lock = threading.RLock()
        self._adoption = threading.Lock()
        self._original_budget = ContextVar('head_keeper_original_budget',default=None)
        self._run_versions = tuple(S.supported_versions(supported_run_versions))
        if floor_path is not None:
            Path(floor_path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.acceptor = HeadAcceptor(self._trust_proxy(), run_genesis_id=anchors.genesis["run_genesis_id"],
                                     t_stale_ms=t_stale_ms, max_skew_ms=max_skew_ms, floor_path=floor_path,
                                     supported_run_versions=supported_run_versions,root_pubkey=anchors.root_pubkey)
        self.accepted: Accepted | None = None
        self._last_run_object: dict | None = None
        self.trust: C.TrustStore | None = None
        self.crl_baseline: tuple[bytes, int] | None = None
        self._candidate: ParticipantTrust | None = None
        self._collect: set[bytes] | None = None
        self._touched: set[bytes] = set()
        self._head_sets: list[set[bytes]] = []
        if self.acceptor.floor is not None:
            self._restore()

    def _restore(self) -> None:
        floor = self.acceptor.floor
        try:
            head_env = self.store.get(floor.head_cid)
            if head_env is None:
                raise DynError(DynStatus.RECORD_REJECTED, "floor head envelope missing")
            head = S.CONTROL_HEAD.decode(
                envelope.verify("control-head", head_env, self.anchors.control_pubkey).body_bytes)
            if head["seq"] != floor.seq or head["lineage_id"] != floor.lineage_id:
                raise DynError(DynStatus.RECORD_REJECTED, "floor head differs from the floor")
            crl = self.store.get(head["crl_cid"])
            if crl is None:
                raise DynError(DynStatus.RECORD_REJECTED, "floor CRL missing")
            crl_trust(self.anchors, None, crl, head["time_unix_ms"], clock=self.clock, max_skew_ms=self.max_skew_ms)
        except DynError as exc:
            raise FirstContactError(FirstContactStatus.RECORD_REJECTED,
                                    f"CRL checkpoint unrecoverable: {exc.status.name}") from None
        self.crl_baseline = (crl, head["time_unix_ms"])

    def _bounded(self, fn):
        cap = REMOTE_CAP_S
        if self.deadline is not None:
            cap = min(cap, self.deadline - time.monotonic())
        budget=self._original_budget.get()
        if budget is not None:
            budget.check()
            cap=min(cap,budget.deadline-time.monotonic())
        result=run_bounded(fn, timeout_s=cap, cancel=self.cancel if budget is None else budget.cancel)
        if budget is not None:budget.check()
        return result

    def load_blob(self, cid: bytes) -> bytes | None:
        """Read immutable bytes without joining an in-progress adoption's inventory."""
        budget=self._original_budget.get()
        if budget is not None:budget.check()
        data = self.store.get(cid)
        if data is None and self.remote:
            data = self._bounded(lambda: self._fetch_remote(cid))
            if data is None or ids.cid(data) != cid:
                return None
            self.store.put(cid, data)
        if budget is not None:budget.check()
        return data

    def fetch(self, cid: bytes) -> bytes | None:
        data = self.load_blob(cid)
        budget = self._original_budget.get()
        if data is not None:
            (self._collect if self._collect is not None else self._touched).add(cid)
        if budget is not None:budget.check()
        return data

    def relays(self) -> list:
        return self._bounded(self.discovery.relays) if self.remote else []

    def _trust_proxy(self):
        keeper = self

        class _Proxy:
            def genesis(self, run_genesis_id):
                anchor = keeper.anchors.genesis
                return anchor if anchor['run_genesis_id'] == run_genesis_id else None

            def __getattr__(self, name):
                with keeper._lock:
                    trust = keeper._candidate
                    if trust is None:
                        # Read-proof verification occurs AFTER adoption. Use
                        # only this keeper's still-current adopted trust cut;
                        # candidate validation keeps its original staged CRL.
                        accepted = keeper.current()
                        floor = keeper.acceptor.floor
                        if (accepted is None or accepted is not keeper.acceptor.adopted
                                or floor is None or floor.head_cid != accepted.head_cid):
                            raise DynError(DynStatus.RETRY_UNAVAILABLE, "no current adopted trust")
                        trust = keeper.trust
                    return getattr(trust, name)

        return _Proxy()

    def current(self) -> Accepted | None:
        """The accepted head if it is still usable now; None otherwise (B4.6 rules 3, 5)."""
        with self._lock:
            acc = self.accepted
            if acc is None:
                return None
            adopted = self.acceptor.adopted
            if acc.head_cid in self.acceptor.disqualified or adopted is None or adopted.head_cid != acc.head_cid:
                self.accepted = None
                return None
            age = self.clock() - acc.head["time_unix_ms"]
            if age < -self.max_skew_ms or age > self.t_stale_ms + self.max_skew_ms:
                return None
            try:
                self.trust.control_service_key(acc.head["lineage_id"], acc.head["signer_key_id"])
            except DynError:
                return None
            return acc

    def _sync(self) -> None:
        adopted = self.acceptor.adopted
        if self.accepted is not None and (adopted is None or adopted.head_cid != self.accepted.head_cid):
            self.accepted = None

    def refresh(self) -> DynStatus | None:
        """Adopt the sidecar's current head if possible; return the refusal status, if any."""
        try:
            self.adopt()
        except DynError as exc:
            return exc.status
        return None

    def adopt(self) -> Accepted:
        """Fetch the sidecar's current head and judge it. Raises one DynError on refusal."""
        # Fetching untrusted transport bytes needs no adoption lock. A slow
        # native query must not prevent readers from checking the still-current
        # accepted cut. All validation and floor changes remain serialized;
        # an intervening adoption can still reject this older fetched view.
        with self._adoption, cbor.decoding_scope():
            view = self._bounded(self.discovery.fetch_control_head)
            with self._lock:
                prepare = self.remote and self.accepted is not None and ids.cid(view.head) != self.accepted.head_cid
                baseline = self.crl_baseline
            if prepare:
                try:
                    self._prefetch_view(view,baseline)
                except DynError:
                    # Prefetch grants no authority and cannot choose a refusal
                    # over the real floor/CRL/signature checks below.
                    pass
            return self._adopt_view(view)

    def _prefetch_view(self, view, baseline):
        """Populate immutable bytes without holding the current/adoption lock.

        An isolated owning validator discovers the exact closure with the same
        bounded fetcher. Its memory-only result is discarded. Only the real
        acceptor below can judge the current floor and install trusted state;
        it repeats ALL original validation using the prepared local bytes.
        """
        with self.store.prepare_blobs() as put:
            self._prepare_view_blobs(view, baseline, put)

    def _prepare_view_blobs(self, view, baseline, put):
        # Availability, schema and source-cover validation can ask for the
        # same immutable blob. Keep a bounded set within this one prefetch.
        # The actual adopter still reads and verifies its own stored closure.
        prepared = {}
        prepared_bytes = 0
        prepared_lock = threading.Lock()

        def fetch(cid):
            nonlocal prepared_bytes
            budget=self._original_budget.get()
            if budget is not None:budget.check()
            with prepared_lock:
                cached = prepared.get(cid)
            if cached is not None:
                return cached
            data = self.store.get(cid)
            if data is None:
                data = self._bounded(lambda:self._fetch_remote(cid))
                if data is None or ids.cid(data) != cid:return None
                put(cid,data)
            with prepared_lock:
                if cid not in prepared and len(prepared) < 4096 and prepared_bytes + len(data) <= (16 << 20):
                    prepared[cid] = data
                    prepared_bytes += len(data)
            return data
        head = S.CONTROL_HEAD.decode(envelope.open_envelope(view.head)['body'])
        crl = fetch(head['crl_cid'])
        if crl is None:raise DynError(DynStatus.RETRY_UNAVAILABLE)
        trust = ParticipantTrust(crl_trust(self.anchors,baseline,crl,head['time_unix_ms'],
            clock=self.clock,max_skew_ms=self.max_skew_ms),self.anchors,fetch)
        preparation = HeadAcceptor(trust,run_genesis_id=self.anchors.genesis['run_genesis_id'],
            t_stale_ms=self.t_stale_ms,max_skew_ms=self.max_skew_ms,
            supported_run_versions=self._run_versions,root_pubkey=self.anchors.root_pubkey)
        # The previous inventory can change while we prepare. Membership is
        # only a hint for speculative parallel IO. The verifier still calls
        # fetch for every required CID and repairs a missing or corrupt file.
        previous = self._touched

        def prefetch(cids):
            missing = [cid for cid in dict.fromkeys(cids) if cid not in previous
                       and not (self.store.directory / cid.hex()).is_file()]
            if len(missing) < 2:
                return
            # Only one spare reader. Join each pair before starting the next
            # so a refusal cannot leave queued reads behind the original budget.
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='head-closure') as reader:
                for index in range(0, len(missing) - 1, 2):
                    other = reader.submit(copy_context().run, fetch, missing[index + 1])
                    current = fetch(missing[index])
                    if other.result() is None or current is None:
                        raise DynError(DynStatus.RETRY_UNAVAILABLE, 'cited closure blob unavailable')

        preparation.offer(view.head, fetch=fetch, served_by=set(view.served_by),
                          receipt_ms=self.clock(), prefetch=prefetch)

    @contextmanager
    def read_budget(self,*,deadline,cancel=None):
        """Keep head acquisition and subsequent closure IO in one allocation.

        Nested reads inherit every earlier deadline and cancellation source.
        This request-local context changes no global keeper/poller budget and
        supplies no head authority; all original owning validators still run.
        """
        from mesh.runtime.committed_reads import ReadBudget
        keeper=self
        class Cancel:
            def is_set(self):
                return bool((cancel and cancel.is_set()) or (keeper.cancel and keeper.cancel.is_set())
                    or (prior is not None and prior.cancel is not None and prior.cancel.is_set()))
        prior=self._original_budget.get()
        bounds=[deadline]
        if self.deadline is not None:bounds.append(self.deadline)
        if prior is not None:bounds.append(prior.deadline)
        end=min(bounds)
        budget=ReadBudget(end,Cancel())
        token=self._original_budget.set(budget)
        try:
            budget.check()
            yield budget
            budget.check()
        finally:self._original_budget.reset(token)

    def adopt_current(self,*,deadline,cancel=None):
        """Obtain the original native head under this caller's actual budget.

        No global deadline changes and no independent poller/health refresh.
        Every original pointer, signature, CRL, closure, diversity and floor
        check still belongs to _adopt_view. A late result grants no input.
        """
        with self.read_budget(deadline=deadline,cancel=cancel) as budget:
            with budget.locked(self._adoption),cbor.decoding_scope():
                view=self._bounded(self.discovery.fetch_control_head)
                with budget.locked(self._lock):
                    prepare=self.remote and self.accepted is not None and ids.cid(view.head)!=self.accepted.head_cid
                    baseline=self.crl_baseline
                if prepare:
                    try:self._prefetch_view(view,baseline)
                    except DynError:pass  # Preparation is never authority; the original receiver judges below.
                budget.check()
                result=self._adopt_view(view)
                budget.check()
                return result

    def _adopt_view(self, view) -> Accepted:
        budget=self._original_budget.get()
        with budget.locked(self._lock) if budget is not None else self._lock:
            key = self.anchors.control_pubkey
            pointer = S.HEAD_POINTER.decode(envelope.verify("head-pointer", view.pointer, key).body_bytes)
            if S.binding_of(pointer) != self.anchors.binding:
                raise DynError(DynStatus.WRONG_RUN, "head pointer is for another run")
            head_cid = ids.cid(view.head)
            if pointer["head_cid"] != head_cid:
                raise DynError(DynStatus.RECORD_REJECTED, "head pointer names another head")
            head = S.CONTROL_HEAD.decode(envelope.open_envelope(view.head)["body"])
            if head["seq"] != pointer["seq"] or head["time_unix_ms"] != pointer["time_unix_ms"] \
                    or head["lineage_generation"] != pointer["lineage_generation"]:
                raise DynError(DynStatus.RECORD_REJECTED, "head pointer disagrees with the head")
            self._sync()
            if self.accepted is not None and self.accepted.head_cid == head_cid:
                usable = self.current()
                if usable is None:
                    raise DynError(DynStatus.HEAD_STALE, "the served head is no longer usable")
                return usable
            floor = self.acceptor.floor
            if floor is not None and head["lineage_id"] == floor.lineage_id and head["seq"] <= floor.seq \
                    and head_cid != floor.head_cid and self.crl_baseline is not None:
                # This head can never be adopted (rule 6), but A1 must still see it first for rule 5
                # (C-RC2-15). Its refusal comes from A1 under the checkpoint trust, before the CRL
                # successor check could mask it as a CRL regression.
                self._candidate = ParticipantTrust(
                    crl_trust(self.anchors, None, self.crl_baseline[0], self.crl_baseline[1], clock=self.clock,
                              max_skew_ms=self.max_skew_ms), self.anchors, self.fetch)
                try:
                    self.acceptor.offer(view.head, fetch=self.fetch, served_by=set(view.served_by),
                                        receipt_ms=self.clock())
                except DynError:
                    self._sync()
                    raise
                finally:
                    self._candidate = None
                raise DynError(DynStatus.HEAD_BELOW_FLOOR, "head at or below the floor")
            # Each owning offer reads its own stored bytes, independently of
            # speculative preparation and previous offers. Reuse only the
            # immutable bytes within this offer when different validators
            # request the same CID. Keep the original read budget on hits.
            control_blobs = {}
            retained_bytes = 0
            blob_miss = False

            def fetch(cid):
                nonlocal retained_bytes, blob_miss
                raw = control_blobs.get(cid)
                if raw is not None:
                    if budget is not None:
                        budget.check()
                    return raw
                raw = self.fetch(cid)
                if raw is None:
                    blob_miss = True
                if (raw is not None and len(raw) <= 64 << 10 and len(control_blobs) < 4096
                        and retained_bytes + len(raw) <= 4 << 20):
                    control_blobs[cid] = raw
                    retained_bytes += len(raw)
                return raw

            self._collect = set()
            try:
                crl = fetch(head["crl_cid"])
                if crl is None:
                    raise DynError(DynStatus.RETRY_UNAVAILABLE, "CRL not in the served closure")
                store = crl_trust(self.anchors, self.crl_baseline, crl, head["time_unix_ms"], clock=self.clock,
                                  max_skew_ms=self.max_skew_ms)
                if self.remote:
                    self.store.put(head_cid, view.head)       # before the floor can move (P1-5)
                self._collect.add(head_cid)
                self._candidate = ParticipantTrust(store, self.anchors, fetch)
                try:
                    accepted = self.acceptor.offer(view.head, fetch=fetch, served_by=set(view.served_by),
                                                   receipt_ms=self.clock())
                except DynError as exc:
                    self._sync()
                    if exc.status == DynStatus.RECORD_REJECTED and blob_miss and self.remote:
                        try:
                            latest = self._bounded(self.discovery.fetch_control_head)
                        except Exception:
                            latest = None
                        if latest is not None and latest.head != view.head:
                            raise DynError(
                                DynStatus.RETRY_UNAVAILABLE,
                                "sidecar head rotated during closure fetch",
                            ) from None
                    raise
                finally:
                    self._candidate = None
                collected = self._collect
            finally:
                self._collect = None
            store.set_join_cert_max_lifetime_ms(S.join_cert_max_lifetime_ms(accepted.run_object))
            self.trust, self.accepted = store, accepted
            self._last_run_object = accepted.run_object
            self.crl_baseline = (crl, head["time_unix_ms"])
            self._touched = collected
            if self.remote:
                self._head_sets = (self._head_sets + [collected])[-KEEP_HEADS:]
                keep = set().union(*self._head_sets)
                self.store.retain(keep)
            log.info("parallax head adopted seq=%d cid=%s", accepted.head["seq"], head_cid.hex())
            return accepted


def snapshot_elems(fetch, cid: bytes) -> list[dict]:
    data = fetch(cid)
    if data is None or ids.cid(data) != cid:
        raise DynError(DynStatus.RETRY_UNAVAILABLE, "snapshot not in the closure")
    elems = cbor.decode(data)
    S.snapshot_bytes(elems)
    return elems


def fenced_set(accepted: Accepted, fetch) -> set[tuple[str, int]]:
    """(participant_id, incarnation) of every members-source fence in the head (B2.3.2)."""
    out = set()
    for e in snapshot_elems(fetch, accepted.head["fence_snapshot_cid"]):
        if e["domain"] == "members" and e["k"].startswith("fence/"):
            row = M.FENCE_RECORD.decode(e["row"])
            out.add((row["participant_id"], row["incarnation"]))
    return out


# ---------------------------------------------------------------------------- TrainerView (B3.3.2)

_VIEW_REQUIRED = {
    "v": int, "run_genesis_id": str, "run_id": str, "head_cid": bytes, "head_seq": int, "lineage_id": str,
    "lineage_generation": int, "time_unix_ms": int, "participant_id": str, "participant_term": dict,
    "policy": dict, "run_status": str, "own_rows": list, "xfer_rows": list, "orders": list,
    "relay_set_cid": bytes, "run_object_cid": bytes, "crl_cid": bytes, "controls": list, "control_values": list,
}


def check_ownership_rows(rows: list, elems: list[dict], *, kind: str, participant_id: str, incarnation: int, run_object=None) -> None:
    """B3.3.2: each embedded OwnRow/XferRecord is schema-valid, belongs to the subject, and its
    canonical bytes are the snapshot element at exactly ``(ownership, 0, <kind>/<block>)``.

    Own rows: ``holder_pid/holder_inc`` is the subject. Xfer rows: OPEN and the subject is
    ``from`` or ``to``. A row twice is rejected. Every failure is RECORD_REJECTED.
    """
    from mesh.discovery.records import OWN, XFER

    schema = OWN if kind == "own" else XFER if run_object is None else S.ownership_schema("xfer",run_object)
    by_key = {(e["domain"], e["partition"], e["k"]): e["row"] for e in elems}
    seen: set[int] = set()
    for row in rows:
        try:
            raw = schema.encode(row)
            schema.decode(raw)
        except DynError:
            raise DynError(DynStatus.RECORD_REJECTED, f"{kind} row fails its schema") from None
        block = row["block"]
        if block in seen:
            raise DynError(DynStatus.RECORD_REJECTED, f"{kind} row for block {block} repeated")
        seen.add(block)
        if by_key.get(("ownership", "0", f"{kind}/{block}")) != cbor.encode(row):
            raise DynError(DynStatus.RECORD_REJECTED, f"{kind}/{block} is not the ownership snapshot row")
        if kind == "own":
            subject = (row["holder_pid"], row["holder_inc"]) == (participant_id, incarnation)
        else:
            subject = row["status"] == "OPEN" and (participant_id, incarnation) in (
                (row["from_pid"], row["from_inc"]), (row["to_pid"], row["to_inc"]))
        if not subject:
            raise DynError(DynStatus.RECORD_REJECTED, f"{kind}/{block} is not the subject's")


def _signer_peer(relay_set: dict, signer_kid: bytes) -> bytes:
    for entry in relay_set["entries"]:
        if ids.kid(ids.pubkey_from_peer_id(entry["peer_id"])) == signer_kid:
            return entry["peer_id"]
    raise DynError(DynStatus.NOT_IN_RELAY_SET, "view signer is not a relay of the accepted RelaySet")


def verify_with_keeper(keeper: "HeadKeeper", view_env: bytes, *, participant_id: str, incarnation: int,
                       relay_peer_id: bytes | None = None) -> dict:
    """Verify a view against a usable accepted head, adopting the newest head first when the
    view names another one or no usable head is held (P1-2). ``relay_peer_id`` None means
    the signer must be some relay of the accepted RelaySet (rank side)."""
    opened = envelope.open_envelope(view_env)
    acc = keeper.current()
    if acc is None or opened["_body"].get("head_cid") != acc.head_cid:
        try:
            keeper.adopt()
        except DynError:
            if acc is None:
                raise
        acc = keeper.current()
        if acc is None:
            raise DynError(DynStatus.HEAD_STALE, "no usable accepted head")
    peer = relay_peer_id if relay_peer_id is not None else _signer_peer(acc.relay_set, opened["signer_key_id"])
    return verify_trainer_view(view_env, relay_peer_id=peer, accepted=acc, fetch=keeper.fetch,
                               participant_id=participant_id, incarnation=incarnation)


class HandoffSender:
    """Session side of the rank handoff (round 4): every delivery goes on D's ``rank_channel``.

    Each delivery is ``mesh.participant.seal_delivery``: the canonical record
    ``{v, run_genesis_id, run_id, participant_id, incarnation, delivery_seq, head_cid, head_seq,
    valid_until_ms, state, view_bytes?}`` with HMAC-SHA256 under the per-boot key D gave the
    session in memory, passed to ``channel.send(frame)``. ``delivery_seq`` starts at 1 and
    strictly increases per boot. Nothing is written to the filesystem; the key stays in memory.
    """

    def __init__(self, channel, key: bytes, *, binding: dict, participant_id: str, incarnation: int,
                 relay: tuple[str, str], learner_proof: bytes | None = None):
        if not isinstance(key, (bytes, bytearray)) or len(key) != 32:
            raise ValueError("handoff key must be 32 bytes")
        if not callable(getattr(channel, "send", None)):
            raise ValueError("rank channel must provide send(frame)")
        self.relay = (str(relay[0]), str(relay[1]))
        self._last: dict | None = None
        self._learner_proof: bytes | None = bytes(learner_proof) if learner_proof is not None else None
        self.channel = channel
        self._key = bytes(key)
        self.binding = S.binding_of(binding)
        self.participant_id, self.incarnation = participant_id, incarnation
        self.delivery_seq = 0
        self.withdrawn = False
        self.send_failures = 0
        self._lock = threading.Lock()

    def __repr__(self) -> str:      # never print the key
        return f"HandoffSender(delivery_seq={self.delivery_seq}, withdrawn={self.withdrawn})"

    def _send_locked(self, **fields) -> None:
        """Allocate the next seq, seal and send. Caller MUST hold ``self._lock`` (round 5): relay,
        state selection, seq, ``_last``, ``withdrawn`` and the send itself are one critical section,
        so frames leave in seq order and no state captured earlier is ever re-sent later."""
        from mesh.participant import seal_delivery

        self.delivery_seq += 1
        extra = {"learner_proof": self._learner_proof} if self._learner_proof is not None else {}
        record = dict(v=1, run_genesis_id=self.binding["run_genesis_id"], run_id=self.binding["run_id"],
                      participant_id=self.participant_id, incarnation=self.incarnation,
                      delivery_seq=self.delivery_seq, relay_endpoint=self.relay[0],
                      relay_peer_id=self.relay[1], **extra, **fields)
        self._last = dict(fields)
        self.withdrawn = fields["state"] == "withdrawn"
        try:
            self.channel.send(seal_delivery(self._key, record))
        except ConfigError as exc:
            # D refused the frame (e.g. its retention bound, request D-5). Ranks keep their last
            # state and fail closed when its valid_until passes. Never retried with other bytes.
            self.send_failures += 1
            log.error("ALARM: rank handoff send refused: %s", exc)
            raise DynError(DynStatus.REFUSED_LIMIT, "rank handoff send refused") from None

    def set_learner_proof(
        self,
        proof: bytes,
        *,
        relay_endpoint: str | None = None,
        relay_peer_hex: str | None = None,
    ) -> None:
        """Update the live two-tier learner proof (and active relay) and push an authenticated frame to ranks."""
        with self._lock:
            self._learner_proof = bytes(proof)
            if relay_endpoint is not None and relay_peer_hex is not None:
                self.relay = (str(relay_endpoint), str(relay_peer_hex))
            fields = dict(self._last) if self._last is not None else dict(
                head_cid=b"", head_seq=0, valid_until_ms=0, state="withdrawn"
            )
            self._send_locked(**fields)

    def set_relay(self, endpoint: str, peer_hex: str) -> bool:
        """Primary switched: re-send the CURRENT state (view or withdrawn) carrying the new relay.

        Before any delivery there is nothing to re-send; the next delivery carries it.
        """
        with self._lock:
            if (endpoint, peer_hex) == self.relay:
                return False
            previous, self.relay = self.relay, (endpoint, peer_hex)
            if self._last is not None:
                try:
                    self._send_locked(**self._last)
                except BaseException:
                    # Round 9: not delivered -> keep the old relay so the pool's retry re-sends it.
                    # The allocated delivery_seq stays consumed (gaps are allowed; never reused).
                    self.relay = previous
                    raise
            return True

    def deliver(self, view_env: bytes, *, head_cid: bytes, head_seq: int, valid_until_ms: int) -> None:
        with self._lock:
            self._send_locked(head_cid=head_cid, head_seq=head_seq, valid_until_ms=valid_until_ms, state="view",
                              view_bytes=bytes(view_env))

    def withdraw(self, *, reason: str, head_cid: bytes = b"", head_seq: int = 0) -> None:
        """A withdrawal carries the last head it knew (or empty / 0) and valid_until 0."""
        with self._lock:
            self._send_locked(head_cid=head_cid, head_seq=head_seq, valid_until_ms=0, state="withdrawn")
        log.info("parallax view withdrawn: %s", reason)

    def withdraw_if_delivering(self, *, reason: str, head_cid: bytes = b"", head_seq: int = 0) -> bool:
        """Withdraw only when a view is the current state; check and send under one lock."""
        with self._lock:
            if self._last is None or self.withdrawn:
                return False
            self._send_locked(head_cid=head_cid, head_seq=head_seq, valid_until_ms=0, state="withdrawn")
        log.info("parallax view withdrawn: %s", reason)
        return True


def _owner_schema(schema, value, what: str) -> None:
    try:
        schema.validate(value)
    except DynError as exc:
        raise DynError(DynStatus.RECORD_REJECTED, f"{what} fails its owner schema: {exc.status.name}") from None


def verify_view_controls(body):
    """Keep H's v1 boundary strict; validate v2 values against the same rows.

    PolicyCopy v2 is already validated by check_view_shape. This consumer uses
    H's closed runtime-control schema and existing CID preimages unchanged.
    """
    if body['policy']['v'] == 1:
        return H.verify_view_controls(body)
    _owner_schema(S.POLICY_COPY_V2, body['policy'], 'policy')
    controls, values = body['controls'], body['control_values']
    if len(controls) != len(values):
        raise DynError(DynStatus.RECORD_REJECTED, 'control_values length differs')
    try:
        cbor.check_iarray(controls, ('name',))
        rows = [H.RUNTIME_CONTROL.validate(row) for row in controls]
        if len({row['name'] for row in rows}) != len(rows):
            raise DynError(DynStatus.RECORD_REJECTED, 'duplicate control name')
        if ids.cid(cbor.encode(rows)) != body['policy']['controls_cid']:
            raise DynError(DynStatus.RECORD_REJECTED, 'controls differ from accepted policy')
        result = {}
        for row, raw in zip(rows, values):
            if type(raw) is not bytes or ids.cid(raw) != row['values_cid']:
                raise DynError(DynStatus.RECORD_REJECTED, 'control value CID differs')
            value = cbor.decode(raw)
            if type(value) is not dict:
                raise DynError(DynStatus.RECORD_REJECTED, 'control value is not a map')
            result[row['name']] = value
        return result
    except (DynError, cbor.CanonicalError, TypeError, KeyError):
        raise DynError(DynStatus.RECORD_REJECTED, 'invalid v2 controls') from None


def check_view_shape(body: dict, *, supported_run_versions=(1,)) -> None:
    """Closed TrainerView field set (B3.3 + C-RC2-13) and every embedded record under its OWNER's
    schema: participant_term / fence (A2 members), policy (A1 PolicyCopy), orders (H ORDER, which
    keeps the B3.3.3 unknown-action exception), own/xfer rows (closed B3.6 shapes, checked with their
    snapshot keys in ``check_ownership_rows``), controls and values (H: controls bound to
    ``policy.controls_cid``, each value canonical CBOR map with CID == ``values_cid``).
    Structural failures keep their wire status (MISSING_FIELD / UNKNOWN_FIELD); schema
    failures of embedded records are RECORD_REJECTED.
    """
    envelope.require_fields(body, _VIEW_REQUIRED, {"fence": dict})
    _owner_schema(M.PARTICIPANT_TERM, body["participant_term"], "participant_term")
    if "fence" in body:
        _owner_schema(M.FENCE_RECORD, body["fence"], "fence")
    if not isinstance(body['policy'], dict):
        raise DynError(DynStatus.RECORD_REJECTED, 'policy is not a map')
    if body["policy"].get("v") not in supported_run_versions:
        raise DynError(DynStatus.UNKNOWN_FIELD, "unsupported policy version")
    _owner_schema(S.POLICY_COPIES, body["policy"], "policy")
    for order in body["orders"]:
        if not isinstance(order, dict):
            raise DynError(DynStatus.RECORD_REJECTED, "order is not a map")
        _owner_schema(H.ORDER, order, "order")
    verify_view_controls(body)


def verify_trainer_view(view_env: bytes, *, relay_peer_id: bytes, accepted: Accepted,
                        fetch: Callable[[bytes], bytes | None], participant_id: str, incarnation: int) -> dict:
    """B3.3.2 receiver checks against ``accepted`` (which must be the head the view names).

    Order: serving relay in the accepted RelaySet, relay signature, schema, effect
    context and CID equalities, embedded rows inside the named snapshots, policy
    bytes, H's ``verify_view_controls``. Returns the view body.
    """
    members = {e["peer_id"] for e in accepted.relay_set["entries"]}
    if relay_peer_id not in members:
        raise DynError(DynStatus.NOT_IN_RELAY_SET, "view served by a relay outside the accepted RelaySet")
    body = envelope.verify("trainer-view", view_env, ids.pubkey_from_peer_id(relay_peer_id)).body
    check_view_shape(body, supported_run_versions=(accepted.run_object["v"],))
    head = accepted.head
    if body["head_cid"] != accepted.head_cid:
        if body["head_seq"] < head["seq"]:
            raise DynError(DynStatus.HEAD_BELOW_FLOOR, "view names a head below the floor")
        raise DynError(DynStatus.RETRY_UNAVAILABLE, "view names a head not yet accepted")
    for k in ("run_genesis_id", "run_id", "lineage_id", "lineage_generation"):
        if body[k] != head[k]:
            raise DynError(DynStatus.WRONG_RUN if k != "lineage_generation" else DynStatus.RECORD_REJECTED,
                           f"view {k} differs from the head")
    if body["head_seq"] != head["seq"] or any(body[k] != head[k] for k in ("relay_set_cid", "run_object_cid", "crl_cid")):
        raise DynError(DynStatus.RECORD_REJECTED, "view CIDs differ from the head")
    if body["participant_id"] != participant_id:
        raise DynError(DynStatus.WRONG_INCARNATION, "view names another participant")

    def rows(field: str, domain: str, key: str | None = None) -> list[dict]:
        return [e for e in snapshot_elems(fetch, head[field])
                if e["domain"] == domain and e["partition"] == "0" and (key is None or e["k"] == key)]

    term = rows("participant_term_snapshot_cid", "members", "pterm/" + participant_id)
    if len(term) == 1:
        if term[0]["row"] != cbor.encode(body["participant_term"]):
            raise DynError(DynStatus.RECORD_REJECTED, "participant_term is not the members source row")
        if body["participant_term"].get("incarnation") != incarnation:
            raise DynError(DynStatus.INCARNATION_STALE, "view is for another incarnation")
    elif len(term) == 0:
        from mesh.control import learner_tier as _LT, open_admission as _OA
        if _LT.is_enabled(accepted.run_object) and body["participant_term"] == _LT.tier_learner_participant_term(head, participant_id, incarnation):
            if body["own_rows"] or body["xfer_rows"]:
                raise DynError(DynStatus.RECORD_REJECTED, "tier learner view must carry empty own_rows and xfer_rows")
        elif _OA.light_heads_enabled(accepted.run_object):
            # Under light heads, per-learner pterm/<pid> rows are omitted from signed heads;
            # the relay signs participant_term inside TrainerView and fences remain in fence_snapshot_cid.
            from mesh.control import members as _M
            decoded_term = _M.PARTICIPANT_TERM.decode(cbor.encode(body["participant_term"]))
            if decoded_term["participant_id"] != participant_id:
                raise DynError(DynStatus.RECORD_REJECTED, "participant_term subject differs")
            if decoded_term["source_digest"] == b"\x00" * 32:
                raise DynError(DynStatus.RECORD_REJECTED, "forged synthetic participant_term")
            if decoded_term["status"] != "live":
                raise DynError(DynStatus.REFUSED_AUTH, "participant not live")
        else:
            raise DynError(DynStatus.RECORD_REJECTED, "participant_term is not the members source row")
    else:
        raise DynError(DynStatus.RECORD_REJECTED, "participant_term is not the members source row")
    fence = rows("fence_snapshot_cid", "members", f"fence/{participant_id}/{incarnation}")
    if "fence" in body:
        if len(fence) != 1 or fence[0]["row"] != cbor.encode(body["fence"]):
            raise DynError(DynStatus.RECORD_REJECTED, "fence is not the members source row")
    elif fence:
        raise DynError(DynStatus.RECORD_REJECTED, "view omits the subject's fence")
    check_ownership_rows(body["own_rows"], snapshot_elems(fetch, head["own_snapshot_cid"]), kind="own",
                         participant_id=participant_id, incarnation=incarnation)
    check_ownership_rows(body["xfer_rows"], snapshot_elems(fetch, head["xfer_snapshot_cid"]), kind="xfer",
                         participant_id=participant_id, incarnation=incarnation, run_object=accepted.run_object)
    policy_bytes = fetch(head["policy_cid"])
    if policy_bytes is None or ids.cid(policy_bytes) != head["policy_cid"]:
        raise DynError(DynStatus.RETRY_UNAVAILABLE, "policy not in the closure")
    if cbor.encode(body["policy"]) != policy_bytes:
        raise DynError(DynStatus.RECORD_REJECTED, "policy differs from the head's policy_cid")
    if accepted.run_object['v'] == 2:
        run_env = fetch(head['run_object_cid'])
        if run_env is None or ids.cid(run_env) != head['run_object_cid']:
            raise DynError(DynStatus.REFUSED_DIGEST, 'accepted run bytes unavailable')
        S.validate_policy_binding(body['policy'], accepted.run_object, run_env)
    if body["run_status"] != body["policy"]["run_status"]:
        raise DynError(DynStatus.RECORD_REJECTED, "run_status differs from the policy")
    orders_bytes = fetch(body["policy"]["orders_cid"])
    if orders_bytes is None or ids.cid(orders_bytes) != body["policy"]["orders_cid"]:
        raise DynError(DynStatus.RETRY_UNAVAILABLE, "orders blob not in the closure")
    committed = {cbor.encode(o) for o in cbor.decode(orders_bytes)}
    for order in body["orders"]:
        if cbor.encode(order) not in committed or order.get("participant_id") not in (participant_id, "*"):
            raise DynError(DynStatus.RECORD_REJECTED, "order not committed for this participant")
    return body


# ---------------------------------------------------------------------------- relay pool (B5)


def make_signer(seed: bytes, binding: dict, *, incarnation: int, package_digest: bytes,
                node_identity=None) -> RpcSigner:
    return RpcSigner(seed, **S.binding_of(binding), incarnation=incarnation, protocol_version=PROTOCOL_VERSION,
                     package_digest=package_digest, node_identity=node_identity)


class RelayPool:
    """Primary + two standbys from Y's RelaySelector over the accepted RelaySet."""

    def __init__(self, relay_set: dict, *, selection: dict | None, clock: Callable[[], int] = _wall_ms,
                 rpc_factory: Callable[[str], object] = DynRpcClient, seed: int = 0,
                 probe_timeout_s: float = 2.0, participant_key: bytes | str | None = None,
                 run_object=None, fanout: int = 0, fanout_wait_s: float = 10.0):
        self._lock = threading.RLock()
        self._clock = clock
        self._rpc_factory = rpc_factory
        self._clients: dict[str, object] = {}
        self._closed = False
        self._signer: RpcSigner | None = None
        self._listeners: list = []
        self._last_primary: bytes | None = None
        self.probe_timeout_s = probe_timeout_s
        # [DECISION] One ProbeBudget per participant process: Y's budget is in-process and
        # there is no network allocator in S1 (Y known gap). trainer_count is unknown to a
        # trainer, so the sampled 64 KiB probe API (B5.4.2) is used; the dyn Probe body is empty.
        budget = ProbeBudget(clock, selection=selection)
        self.selector = RelaySelector(clock, self._probe, seed=seed, selection=selection, service="bulk",
                                      budget=budget, participant_key=participant_key,
                                      run_object=run_object)
        self.relay_set = relay_set
        with self._lock:
            self.selector.set_relays(relay_set["entries"], relay_set)
        try:
            first = [self.endpoint(peer) for peer in (self.primary(), *self.standbys())]
            if fanout and fanout > 1:
                # Sealed relay_tier_policy.wide_area.join_fanout: the same clients, built side by side and
                # connected before the first request (each costs five round trips one after the other).
                self._open_together(list(dict.fromkeys(first)), int(fanout), float(fanout_wait_s))
            for endpoint in first:
                self._client(endpoint)
        except BaseException:
            try:
                self.close()
            except Exception:
                pass  # Preserve the original construction failure.
            raise

    def set_signer(self, signer: RpcSigner) -> None:
        self._signer = signer

    def on_primary_change(self, listener: Callable[[bytes, str], None]) -> None:
        """``listener(peer_id, endpoint)`` after any call/tick that changed the primary."""
        with self._lock:
            self._listeners.append(listener)
            self._last_primary = self.selector.assignment().primary

    def _notify_primary(self) -> None:
        """Round 7: ONE critical section (the pool RLock) covers reading Y's current primary,
        resolving its endpoint, updating the marker and delivering to listeners. Notifications
        are therefore delivered in the order primaries changed, and the last one delivered is
        always Y's current primary. Lock order: pool lock -> listener locks (the handoff
        sender's); no listener calls back into the pool."""
        with self._lock:
            peer = self.selector.assignment().primary
            if peer == self._last_primary:
                return
            endpoint = multiaddr_hostport(self.selector.dial(self.selector.endpoint(peer, "bulk"))["multiaddr"])
            previous, self._last_primary = self._last_primary, peer
            failed = False
            for listener in list(self._listeners):
                try:
                    listener(peer, endpoint)
                except Exception:  # noqa: BLE001 - a listener never breaks the RPC path
                    failed = True
                    log.exception("primary-change listener failed")
            if failed:
                # [DECISION] Not delivered: keep the old marker so the next call/tick retries it.
                self._last_primary = previous

    def set_relay_set(self, relay_set: dict) -> None:
        with self._lock:
            if relay_set is not self.relay_set:
                self.selector.set_relays(relay_set["entries"], relay_set)
                self.relay_set = relay_set

    def primary(self) -> bytes:
        with self._lock:
            return self.selector.assignment().primary

    def standbys(self) -> tuple[bytes, ...]:
        with self._lock:
            return tuple(self.selector.assignment().standbys)

    def selected_peers(self) -> tuple[bytes, ...]:
        """Current Y choices only; each call_peer still repeats eligibility."""
        with self._lock:
            assignment=self.selector.assignment()
            return tuple(dict.fromkeys((assignment.primary,*assignment.standbys)))

    def peers(self) -> tuple[bytes, ...]:
        """All active relay peer IDs from the signed RelaySet, primary and standbys first (N1)."""
        with self._lock:
            assignment = self.selector.assignment()
            ordered: list[bytes] = [assignment.primary, *assignment.standbys]
            for entry in (self.relay_set or {}).get("entries", ()):
                if entry.get("status") == "active" and "peer_id" in entry:
                    ordered.append(bytes(entry["peer_id"]))
            return tuple(dict.fromkeys(ordered))

    def client_for(self, peer: bytes):
        """Return the direct RPC client for one specific relay peer (never routes to a standby, N1)."""
        with self._lock:
            ep = self.endpoint(bytes(peer))
            return self._client(ep)

    def endpoint(self, peer: bytes) -> str:
        with self._lock:
            return multiaddr_hostport(self.selector.dial(self.selector.endpoint(peer, "bulk"))["multiaddr"])

    def client_for_endpoint(self, endpoint: str):
        """The direct RPC client of one relay endpoint (``host:port``), built when first asked for."""
        return self._client(str(endpoint))

    def _client(self, endpoint: str):
        with self._lock:
            if self._closed:
                raise DynError(DynStatus.RETRY_UNAVAILABLE, 'relay pool closed')
            client = self._clients.get(endpoint)
            if client is None:
                client = self._clients[endpoint] = self._rpc_factory(endpoint)
            return client

    def close_clients_except(self, endpoints) -> int:
        """Close the clients of every relay endpoint that is neither named here nor the primary or a standby
        (a learner that connected to every relay to measure them keeps the near ones). Returns how many."""
        keep = {str(e) for e in endpoints}
        with self._lock:
            keep.update(self.endpoint(peer) for peer in (self.primary(), *self.standbys()))
            gone = [(e, c) for e, c in self._clients.items() if e not in keep]
            for endpoint, _client in gone:
                self._clients.pop(endpoint, None)
        for _endpoint, client in gone:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        return len(gone)

    def open_clients(self, endpoints, *, parallel: int = 8, wait_s: float = 10.0) -> None:
        """Build and connect the clients of these relay endpoints together (see ``_open_together``)."""
        self._open_together(list(dict.fromkeys(str(e) for e in endpoints)), int(parallel), float(wait_s))

    def _open_together(self, endpoints: list[str], parallel: int, wait_s: float) -> None:
        """Build the clients of ``endpoints`` at most ``parallel`` at once and wait (bounded) until each is
        connected. A client that cannot be built is left to the ordinary path, which raises as before."""
        todo = [e for e in endpoints if e not in self._clients]
        if not todo:
            return
        built: dict[str, object] = {}
        gate = threading.Semaphore(max(1, parallel))

        def build(endpoint: str) -> None:
            with gate:
                try:
                    client = self._rpc_factory(endpoint)
                except Exception:  # noqa: BLE001 - the serial path reports it
                    return
                built[endpoint] = client
                ready = getattr(client, "wait_ready", None)
                if callable(ready):
                    try:
                        ready(wait_s)
                    except Exception:  # noqa: BLE001 - not connected yet: the first request connects
                        pass

        threads = [threading.Thread(target=build, args=(e,), name="relay-pool-open", daemon=True) for e in todo]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        with self._lock:
            for endpoint, client in built.items():
                if self._closed or endpoint in self._clients:
                    try:
                        client.close()
                    except Exception:  # noqa: BLE001
                        pass
                else:
                    self._clients[endpoint] = client

    def _probe(self, endpoint: dict, byte_limit: int):
        """Y's probe sender: an authenticated empty DynProbe.Probe (B4.7); None before Join.

        [DECISION] Honest RTT-only sample: ``bytes_sent=0``, no down/up figures. B4.7 fixes
        the Probe payload at 0 bytes and R0 registers no sized sampling method (no DynBlob
        Get), so a 64 KiB B5.4.2 sample cannot be sent; nothing is synthesised. Throughput
        terms stay absent until R0/E provide a sized sample and the trainer bulk transport
        reports passive samples (requests R0-2, TRANSPORT-1).
        """
        signer = self._signer
        if signer is None:
            return None
        try:
            client = self._client(multiaddr_hostport(endpoint["multiaddr"]))
            auth = signer.sign("Probe", b"")
            started = time.monotonic()
            try:
                reply = client.probe(auth, timeout_s=self.probe_timeout_s)
            finally:
                signer.forget_reply("Probe", cbor.decode(cbor.decode(auth)["body"])["sequence"])
        except TransportFailure:
            return ProbeSample(ok=False)
        except DynError:
            return None
        rtt_us = max(1, int((time.monotonic() - started) * 1_000_000))
        return ProbeSample(ok=reply.ok, rtt_us=rtt_us if reply.ok else None, bytes_sent=0)

    def tick(self) -> None:
        with self._lock:
            self.selector.tick()
        self._notify_primary()

    def ingest_health(self, infos) -> int:
        """Feed each signed RelayHealth (discovery ``relays()``) to Y, which verifies it (P2-7).

        Y checks the subject's signature, schema, RelaySet membership, run, capacity, expiry
        and a strictly greater seq. A rejected advert is dropped. Returns the accepted count.
        """
        accepted = 0
        for info in infos or ():
            data = getattr(info, "health", b"") or b""
            if not data:
                continue
            try:
                with self._lock:
                    self.selector.ingest_health(data)
                accepted += 1
            except DynError as exc:
                log.debug("relay health dropped: %s", exc.status.name)
        return accepted

    def busy_until(self, peer: bytes) -> int:
        """Y's B5.5.2 refusal deadline for ``peer`` (0 when eligible)."""
        with self._lock:
            return self.selector.retry_deadline_ms(peer) or 0

    def call(self, invoke: Callable[[object, float, threading.Event | None], RpcReply], *, budget_s: float,
             attempt_s: float, cancel: threading.Event | None = None, tick: bool = True,
             retry_head_mismatch: bool = False, verify_reply=None, exclude_peers=(),
             spread: bool = False, rotate: int = 0) -> tuple[bytes, RpcReply]:
        """Send one request (same signed bytes) to primary, then standbys.

        Transport failures and RETRYABLE statuses move to the next relay; pinned
        reads can also opt into trying the same request on a standby after a head
        mismatch. Other statuses, including authorization refusals, are terminal.
        exclude_peers omits recipients already tried for that same request.
        The primary is switched only
        by the selector's B5.2 SLO / B5.5.2 refusal rules, never by one failure. A relay
        inside its RELAY_BUSY ``retry_after`` window is never invoked, standby or not (P1-6).
        """
        try:
            return self._call(invoke, budget_s=budget_s, attempt_s=attempt_s, cancel=cancel, tick=tick,
                retry_head_mismatch=retry_head_mismatch, verify_reply=verify_reply,
                exclude_peers=exclude_peers, spread=spread, rotate=rotate)
        finally:
            self._notify_primary()

    def call_peer(self, peer, invoke, *, budget_s, attempt_s, cancel=None):
        """One physical replica from the currently accepted RelaySet.

        Durability requires distinct relay signatures. A successful primary
        must not satisfy a request for a second replica. Selection eligibility,
        busy windows and passive observations still apply to this exact peer.
        """
        with self._lock:
            if peer not in {row['peer_id'] for row in self.relay_set['entries']}:
                raise DynError(DynStatus.NOT_IN_RELAY_SET, 'replica is outside accepted RelaySet')
        try:
            return self._call(invoke, budget_s=budget_s, attempt_s=attempt_s,
                cancel=cancel, tick=False, peers=(peer,))
        finally:
            self._notify_primary()

    def _call(self, invoke, *, budget_s: float, attempt_s: float, cancel, tick: bool,
              peers=None, retry_head_mismatch=False, verify_reply=None, exclude_peers=(),
              spread: bool = False, rotate: int = 0) -> tuple[bytes, RpcReply]:
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
               for v in (budget_s, attempt_s)):
            raise DynError(DynStatus.REFUSED_DEADLINE, 'finite positive RPC budgets required')
        deadline = time.monotonic() + budget_s
        if tick:
            self.tick()
        last: DynError | RpcReply | None = None
        excluded = frozenset(exclude_peers)
        if peers is None:
            order = (self.primary(), *self.standbys())
            if len(order) > 1:
                if rotate:
                    shift = int(rotate) % len(order)
                    order = order[shift:] + order[:shift]
                elif spread:
                    with self._lock:
                        idx = getattr(self, "_spread_seq", 0) % len(order)
                        self._spread_seq = getattr(self, "_spread_seq", 0) + 1
                    order = order[idx:] + order[:idx]
            if os.environ.get("MESH_RELAY_POOL_EXTENDED_FALLBACK", "1").strip().lower() not in (
                "0", "false", "no", "off",
            ):
                seen = set(order)
                with self._lock:
                    entries = list((getattr(self, "relay_set", None) or {}).get("entries") or ())
                extras = [
                    row for row in entries
                    if row.get("status", "active") == "active" and row.get("peer_id") not in seen
                ]
                if extras:
                    # Prefer voter relays first so singleton-leader RPCs (RETRY_NOT_LEADER)
                    # reach the elected leader immediately when R > 3.
                    extras.sort(key=lambda r: (0 if r.get("voter") else 1, r["peer_id"]))
                    order = order + tuple(r["peer_id"] for r in extras)
        else:
            order = peers
        for peer in order:
            if peer in excluded:
                continue
            if cancel is not None and cancel.is_set():
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            with self._lock:
                eligible = self.selector.is_eligible(peer, self._clock())
            if not eligible:
                if last is None:
                    last = RpcReply(DynStatus.RELAY_BUSY, self.busy_until(peer), b"")
                continue
            client = self._client(self.endpoint(peer))
            started = time.monotonic()
            try:
                reply = invoke(client, min(attempt_s, remaining), cancel)
            except TransportFailure as exc:
                with self._lock:
                    self.selector.observe(peer, ok=False)
                last = exc
                continue
            if (type(reply) is not RpcReply or type(reply.body) is not bytes
                    or type(reply.retry_after_ms) is not int or reply.retry_after_ms < 0
                    or type(reply.status) is not DynStatus):
                raise DynError(DynStatus.RECORD_REJECTED, 'invalid relay reply shape')
            rtt_us = max(1, int((time.monotonic() - started) * 1_000_000))
            with self._lock:
                self.selector.observe(peer, ok=True, rtt_us=rtt_us)
                if reply.status == DynStatus.RELAY_BUSY:
                    try:
                        # Y stores the clamped deadline first (retry_deadline_ms / is_eligible).
                        # [DECISION] StatusReply carries no suggestions field; an empty list is legal (Y).
                        self.selector.note_refusal(peer, reply.retry_after_ms, [])
                    except DynError as exc:
                        log.info("relay refusal not re-planned by Y: %s", exc.status.name)
            if reply.status in RETRYABLE or (retry_head_mismatch and reply.status in
                    (DynStatus.HEAD_BELOW_FLOOR,DynStatus.HEAD_STALE)):
                last = reply
                continue
            if reply.ok and verify_reply is not None:
                try:
                    verify_reply(peer, reply)
                except DynError as exc:
                    if not retry_head_mismatch or exc.status not in (
                            DynStatus.HEAD_BELOW_FLOOR,DynStatus.HEAD_STALE,DynStatus.RETRY_UNAVAILABLE):
                        raise
                    # An OK transport reply can still name a different head.
                    # Try the SAME signed request on the next accepted relay;
                    # bad signatures/authority/schema errors remain terminal.
                    last = exc
                    continue
            if time.monotonic() >= deadline:
                raise DynError(DynStatus.REFUSED_DEADLINE, 'late relay verification')
            if cancel is not None and cancel.is_set():
                raise DynError(DynStatus.RETRY_UNAVAILABLE, 'relay request cancelled')
            return peer, reply
        if isinstance(last, RpcReply):
            raise DynError(last.status, "every selected relay refused for now")
        if isinstance(last, DynError):
            raise last
        raise TransportFailure("no time left to reach a relay")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            clients = tuple(self._clients.items())
        error = None
        for endpoint, client in clients:
            try:
                client.close()
                with self._lock:
                    self._clients.pop(endpoint, None)
            except Exception as exc:
                error = error or exc
        if error is not None:
            raise error


# ---------------------------------------------------------------------------- heartbeats (B3.5.4)


class DynHeartbeatSink:
    """D's HeartbeatSink: signs each report (domain ``heartbeat``) and submits it via the pool.

    [DECISION] The heartbeat ``sequence`` is the supervisor's report sequence (first 1,
    strictly increasing per incarnation, B3.5.4) and is also the RpcAuth sequence for
    method Heartbeat (R0 requires them equal). B's NodeIdentity holds no heartbeat
    counter; a new incarnation starts a new RpcSigner, so the counter restarts at 1 as
    the contract requires.
    [DECISION] One submission may take at most ``T_hb_max`` (after that the report is
    no longer fresh); each relay attempt gets at most ``T_hb + max_skew`` because the
    relay answers only after its T_hb batch commits.
    """

    def __init__(self, pool: RelayPool, *, seed: bytes, binding: dict, participant_id: str, incarnation: int,
                 signer: RpcSigner, rank_count: int, timing_ms: dict, cancel: threading.Event | None = None,
                 evidence_path: Path | None = None, learner_session_client=None):
        self.pool = pool
        self.seed = seed
        self.binding = S.binding_of(binding)
        self.participant_id = participant_id
        self.incarnation = incarnation
        self.signer = signer
        self.rank_count = rank_count
        self.budget_s = timing_ms["T_hb_max"] / 1000.0
        self.attempt_s = (timing_ms["T_hb"] + timing_ms["max_skew"]) / 1000.0
        self.cancel = cancel
        self.accepted = 0
        self.last_relay: bytes | None = None
        self.evidence_path = evidence_path
        self.learner_session_client = learner_session_client
        self._evidence_lock = threading.Lock()
        self._evidence_sequence = 0
        self._refusal_sequence = 0

    def current_learner_proof(self) -> bytes | None:
        client = self.learner_session_client
        return None if client is None else client.proof()

    def _retain_refusal(self, data, auth, sequence, status, started_ns, *, peer=None):
        if self.evidence_path is None:
            return
        try:
            from mesh.runtime.fleet_owner import OwnerRpcJournal
            # Local transport history only. A status/PID/file never authorizes
            # control success: independent consumers still owe the original
            # signed source, same-boot budget, real wire denial and relay health.
            value = dict(v=1, heartbeat=data, rpc_auth=auth, status=int(status),
                outcome_kind='error' if peer is None else 'reply',
                boot_id=OwnerRpcJournal._boot_identity(), started_monotonic_ns=started_ns,
                deadline_monotonic_ns=started_ns+int(self.budget_s*1e9),
                **({} if peer is None else dict(peer=peer)))
            raw = cbor.encode(value)
            if len(raw) > 128 << 10:
                raise OSError('CPU heartbeat refusal evidence exceeds its bound')
            with self._evidence_lock:
                if sequence > self._refusal_sequence:
                    path = self.evidence_path.with_name(self.evidence_path.name+'.refusal')
                    atomic_write(path, raw)
                    self._refusal_sequence = sequence
        except (OSError, DynError):
            # Retention cannot replace the original RPC refusal/ambiguity.
            log.exception('CPU causal heartbeat refusal retention failed')

    def submit(self, report) -> None:
        if (report.participant_id, report.incarnation) != (self.participant_id, self.incarnation):
            raise DynError(DynStatus.WRONG_INCARNATION, "report is for another participant/incarnation")
        if {k: getattr(report, k) for k in self.binding} != self.binding:
            raise DynError(DynStatus.WRONG_RUN, "report is for another run")
        if len(report.rank_progress) != self.rank_count:
            raise DynError(DynStatus.RECORD_REJECTED, "rank_progress length differs from rank_count")
        if self.learner_session_client is not None:
            self.learner_session_client.heartbeat()
            self.accepted += 1
            self.last_relay = self.learner_session_client.active_relay
            return
        body = dict(v=1, **self.binding, participant_id=self.participant_id, incarnation=self.incarnation,
                    sequence=int(report.sequence), time_unix_ms=int(report.time_unix_ms),
                    rank_progress=[int(x) for x in report.rank_progress])
        data = envelope.sign("heartbeat", M.HEARTBEAT.encode(body), self.seed)
        auth = self.signer.sign("Heartbeat", data, sequence=int(report.sequence))
        started_ns = time.monotonic_ns()
        try:
            peer, reply = self.pool.call(lambda c, t, cn: c.heartbeat(auth, data, timeout_s=t, cancel=cn),
                                         budget_s=self.budget_s, attempt_s=self.attempt_s, cancel=self.cancel)
        except DynError as exc:
            self._retain_refusal(data, auth, body['sequence'], exc.status, started_ns)
            raise
        finally:
            self.signer.forget_reply("Heartbeat", int(report.sequence))
        if not reply.ok:
            self._retain_refusal(data, auth, body['sequence'], reply.status, started_ns, peer=peer)
            raise DynError(reply.status, "heartbeat refused")
        self.accepted += 1
        self.last_relay = peer
        if self.evidence_path is not None:
            try:
                # Original signed bytes, after the real successful RPC. This
                # never increments progress, extends a deadline or certifies
                # a session; the causal observer must verify the committed
                # source separately. Retention IO cannot replace an RPC's
                # actual outcome. Missing evidence keeps qualification open.
                from mesh.participant.cpu_heartbeat_evidence import retain
                # Timed-out original submits can finish after a later R1
                # acknowledgment. Keep each exact history identity, but do
                # not roll the latest published acknowledgment backward.
                # Only post-RPC IO is serialized; no authority is cached.
                with self._evidence_lock:
                    retain(self.evidence_path,data,sequence=body['sequence'])
                    if body['sequence'] > self._evidence_sequence:
                        atomic_write(self.evidence_path,data)
                        self._evidence_sequence = body['sequence']
            except OSError:
                log.exception('CPU causal heartbeat retention failed')


# ---------------------------------------------------------------------------- PullView poller


# Fields that change with every head even when the view's content does not.
_HEAD_BOUND = frozenset({"head_cid", "head_seq", "time_unix_ms", "crl_cid"})


class ViewPoller:
    """Refreshes the head, ingests RelayHealth, pulls the TrainerView, verifies it (B3.3.2), and
    writes it atomically for the ranks. No usable head -> no view is delivered (B4.6 rule 5)."""

    # After a pass that was refused the next pass starts no sooner than this, whoever asks for it
    # (``_wait_after_refusal``). A pass that succeeded is followed at once by a requested one, as always.
    REFUSED_RETRY_MIN_S = 0.25

    def __init__(self, pool: RelayPool, keeper: HeadKeeper, *, signer: RpcSigner, participant_id: str,
                 incarnation: int, writer: HandoffSender, interval_s: float, attempt_s: float,
                 cancel: threading.Event | None = None, native_head_marker: Path | None = None,
                 learner_tier: bool = False, learner_session_client=None):
        self.pool, self.keeper, self.signer, self.writer = pool, keeper, signer, writer
        self.participant_id, self.incarnation = participant_id, incarnation
        self.interval_s, self.attempt_s = interval_s, attempt_s
        self.cancel = cancel or threading.Event()
        self._native_head_marker = native_head_marker
        self._learner_tier = bool(learner_tier)
        self._learner_session_client = learner_session_client
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._refresh_lock = threading.Lock()
        self._full_refresh = True
        self._head_hint_cid = None
        self._head_hint_retry_at = 0.
        self.latest: dict | None = None
        self.latest_env: bytes | None = None
        self.latest_relay: bytes | None = None
        self._delivery_lock = threading.Lock()
        self.accepted = 0
        self.delivered = 0
        self._material: bytes | None = None
        self._valid_until = 0
        self.health_accepted = 0
        self.rejected: list[DynStatus] = []
        self._thread = threading.Thread(target=self._run, name="parallax-view-poller", daemon=True)

    def start(self) -> "ViewPoller":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def request_refresh(self) -> None:
        """Wake original authenticated head/view polling after a stale read."""
        with self._refresh_lock:
            self._full_refresh = True
            self._wake.set()

    def request_head_refresh(self) -> None:
        """Read the native head now; pull a view if its identity changed.

        This hint never delivers or renews an existing view. Normal periodic
        full polling and explicit full refresh requests retain all checks.
        """
        self._wake.set()

    def request_head_refresh_once(self, head_cid: bytes) -> bool:
        """Coalesce bursts of pacing hints for an immutable accepted head.

        This records only scheduling, never a successful source/lease/view
        check. A refresh can finish before a later native successor exists,
        so the same old head may request another attempt after one second.
        The event retains at most one queued wake. Explicit refused-source
        hints and periodic polling keep their original behavior and validity.
        """
        with self._refresh_lock:
            now = time.monotonic()
            if self._head_hint_cid == head_cid and now < self._head_hint_retry_at:
                return False
            self._head_hint_cid = head_cid
            self._head_hint_retry_at = now + 1.
        self.request_head_refresh()
        return True

    def snapshot(self):
        """One delivered original envelope/relay pair, still requiring verification."""
        with self._delivery_lock:
            return self.latest_env, self.latest_relay

    def verify(self, view_env: bytes, relay_peer_id: bytes) -> dict:
        body = verify_with_keeper(self.keeper, view_env, participant_id=self.participant_id,
                                  incarnation=self.incarnation, relay_peer_id=relay_peer_id)
        self.pool.set_relay_set(self.keeper.accepted.relay_set)
        return body

    def verify_current_reply(self, peer, reply):
        """Judge this serving relay before choosing its transport success.

        A reply can name a newer head than the initial native refresh. Keep
        the original verify_with_keeper adoption opportunity before judging
        that reply; merely trying more relays would chase newer views forever.
        The pool and its caller still reject a result after their deadlines.
        """
        return self.verify(reply.body, peer)

    def refresh(self) -> None:
        """Independent head refresh + RelayHealth ingestion (P1-2, P2-7)."""
        self.keeper.refresh()
        acc = self.keeper.current()
        if acc is not None:
            self.pool.set_relay_set(acc.relay_set)
        try:
            self.health_accepted += self.pool.ingest_health(self.keeper.relays())
        except DynError as exc:
            log.debug("relay feed unavailable: %s", exc.status.name)

    def poll_once(self) -> dict:
        if self._learner_tier:
            # Refresh accepted head and keep the session client's signed relay list up to date,
            # then fall through to PullView so tier learners receive a verified head-bound view
            # without ever appearing in head snapshots (Item 1).
            self.keeper.refresh()
            acc = self.keeper.current()
            if acc is None:
                self._withdraw("no usable accepted head")
                raise DynError(DynStatus.HEAD_STALE, "no usable accepted head")
            self.pool.set_relay_set(acc.relay_set)
            if self._learner_session_client is not None and hasattr(self._learner_session_client, "set_relays"):
                self._learner_session_client.set_relays(list(self.pool.peers()))
        if self.keeper.current() is None:
            self.keeper.refresh()
            if self.keeper.current() is None:
                self._withdraw("no usable accepted head")
                raise DynError(DynStatus.HEAD_STALE, "no usable accepted head; views are not delivered")
        data = pull_view_body(self.participant_id)
        auth = self.signer.sign("PullView", data)
        sequence = cbor.decode(cbor.decode(auth)["body"])["sequence"]
        try:
            peer, reply = self.pool.call(lambda c, t, cn: c.pull_view(auth, data, timeout_s=t, cancel=cn),
                                         budget_s=self.attempt_s * 3, attempt_s=self.attempt_s, cancel=self.cancel,
                                         retry_head_mismatch=True, verify_reply=self.verify_current_reply)
        finally:
            self.signer.forget_reply("PullView", sequence)
        if not reply.ok:
            raise DynError(reply.status, "PullView refused")
        body = self.verify(reply.body, peer)
        acc = self.keeper.current()
        if acc is None or acc.head_cid != body["head_cid"]:
            self._withdraw("head became unusable during verification")
            raise DynError(DynStatus.HEAD_STALE, "no usable accepted head")
        # The view's authority ends with its head's B4.6 freshness window.
        valid_until = acc.head["time_unix_ms"] + self.keeper.t_stale_ms + self.keeper.max_skew_ms
        material = ids.sha256(cbor.encode({k: v for k, v in body.items() if k not in _HEAD_BOUND}))
        # [DECISION] (D-5 mitigation) A frame is sent only when the view's content changed, the
        # ranks hold a withdrawal, or the delivered validity is within half a freshness window of
        # running out. A new head with the same content alone does not cost a frame.
        margin = (self.keeper.t_stale_ms + self.keeper.max_skew_ms) // 2
        due = (self.writer.withdrawn or material != self._material
               or self.keeper.clock() >= self._valid_until - margin)
        if due:
            self.writer.deliver(reply.body, head_cid=acc.head_cid, head_seq=acc.head["seq"],
                                valid_until_ms=valid_until)
            self._material, self._valid_until = material, valid_until
            self.delivered += 1
        with self._delivery_lock:
            self.latest, self.latest_env, self.latest_relay = body, reply.body, peer
        self.accepted += 1
        return body

    def _withdraw(self, reason: str) -> None:
        last = self.latest or {}
        self.writer.withdraw_if_delivering(reason=reason, head_cid=last.get("head_cid", b""),
                                           head_seq=last.get("head_seq", 0))

    def _native_head_stamp(self):
        if self._native_head_marker is not None:
            try:
                state = self._native_head_marker.stat()
            except OSError:
                return None
            return state.st_dev, state.st_ino, state.st_mtime_ns
        return None

    def _wait_for_input(self, next_poll, previous_stamp):
        # The native publisher replaces its local marker atomically. A name
        # change is only a wakeup: the poller reads the actual native API,
        # verifies the complete head and obtains the signed view as usual.
        while not self.cancel.is_set() and not self._stop.is_set():
            remaining = next_poll - time.monotonic()
            if remaining <= 0:
                return
            if self._native_head_marker is not None:
                if self._native_head_stamp() != previous_stamp:
                    return
                remaining = min(remaining, .1)
            if self._wake.wait(remaining):
                return

    def _wait_after_refusal(self, not_before, previous_stamp):
        # A pass that ended in a refusal (no usable head, a relay that does not answer) is not repeated
        # at once because somebody asks: a rank whose permission is refused asks again on every poll
        # (``DynamicLearner._check_scoped``), and each pass is three calls to the sidecar: a learner in a
        # hold made some 80 passes a second (an unpublished measurement). The request stays queued. A new
        # native head (the marker file) ends the wait at once, as does the stop.
        while not self.cancel.is_set() and not self._stop.is_set():
            remaining = not_before - time.monotonic()
            if remaining <= 0:
                return
            if self._native_head_marker is not None and self._native_head_stamp() != previous_stamp:
                return
            if self._stop.wait(min(remaining, .05)):
                return

    def _run(self) -> None:
        next_poll = 0.
        while not (self._stop.is_set() or self.cancel.is_set()):
            with self._refresh_lock:
                requested = self._full_refresh
                self._full_refresh = False
                # Capture full requests atomically. A hint arriving during
                # refresh remains queued for the next iteration.
                self._wake.clear()
            previous_stamp = self._native_head_stamp()
            due = time.monotonic() >= next_poll
            attempted = False
            refused = False
            try:
                with cbor.decoding_scope():
                    self.refresh()
                    current = self.keeper.current()
                    if (requested or due or current is None or self.latest is None
                            or self.latest['head_cid'] != current.head_cid):
                        attempted = True
                        self.poll_once()
            except DynError as exc:
                refused = True
                self.rejected.append(exc.status)
                del self.rejected[:-32]
                log.info("parallax view not taken: %s", exc.status.name)
            except Exception:  # noqa: BLE001 - the poller never dies silently mid-run
                refused = True
                log.exception("parallax view poller failed")
            ended = time.monotonic()
            if requested or due or attempted:
                next_poll = time.monotonic()+self.interval_s
            # Same-head hints do not postpone the original periodic live
            # source check, allocate a new view, or extend delivered validity.
            self._wait_for_input(next_poll, previous_stamp)
            if refused:
                self._wait_after_refusal(ended + self.REFUSED_RETRY_MIN_S, previous_stamp)
            if self._stop.is_set() or self.cancel.is_set():
                return
