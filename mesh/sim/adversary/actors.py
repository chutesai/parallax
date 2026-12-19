"""Real-protocol adversary actors for Classes A (churn), B (resource abuse),
C (protocol abuse), D (data poisoning), and E (Sybil).

Every actor speaks the REAL wire protocols against the running syncer-side
endpoints (relays, pxp2p discovery, admission HTTP, corpus HTTPS, trunk homes,
and etcd) and records structured telemetry:
  - ``attempts``: total adversarial operations attempted
  - ``accepted_hostile``: operations that SUCCEEDED when they should have been refused
  - ``refused_with_reason``: operations explicitly refused with a protocol status/reason
  - ``transport_errors``: timeouts / connection resets (tracked separately, NEVER counted as protocol refusals!)
  - ``by_vector``: per-attack-vector breakdown of attempts / accepted / refused / reasons
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import socket
import ssl
import struct
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import grpc
from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.data.canon_trust import sign_block_http_request
from mesh.discovery.client import DiscoveryClient
from mesh.identity.keys import NodeIdentity
from mesh.participant import boot as PBoot
from mesh.participant import session as SS
from mesh.participant.backends.synthetic.layout import (
    SyntheticFragmentLayout,
    load_layouts_from_genesis,
)
from mesh.participant.backends.synthetic.learner import (
    ClusterEndpoints,
    LearnerBehavior,
    SyntheticLearner,
    _fetch_anchors_with_retry,
    _http_json,
)
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone.trunk_auth import LearnerTrunkAuth, node_id_for_pubkey
from mesh.runtime.backbone.trunk_transport import (
    RelayLearnerTransport,
    TrunkSendRefused,
    TrunkTransportError,
)
from mesh.sim.adversary.payloads import (
    POISON_MODES,
    build_poisoned_expert_payload,
    build_poisoned_trunk_offer,
    tamper_signature_bytes,
)
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D


@dataclass
class AdversaryTelemetry:
    attack_class: str
    attempts: int = 0
    accepted_hostile: int = 0
    refused_with_reason: int = 0
    transport_errors: int = 0
    revoked_accepted_after_revoke: int = 0
    by_vector: dict[str, dict[str, Any]] = field(default_factory=dict)
    refusal_reasons: Counter = field(default_factory=Counter)
    submissions: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(
        self,
        vector: str,
        *,
        accepted: bool,
        reason: str = "",
        transport_error: bool = False,
        counts_as_hostile_violation: bool = True,
    ) -> None:
        with self._lock:
            self.attempts += 1
            entry = self.by_vector.setdefault(
                vector,
                {"attempts": 0, "accepted": 0, "refused": 0, "transport_errors": 0, "reasons": {}},
            )
            entry["attempts"] += 1
            if transport_error:
                self.transport_errors += 1
                entry["transport_errors"] += 1
                r = reason or "transport_error"
                entry["reasons"][r] = entry["reasons"].get(r, 0) + 1
            elif accepted:
                if counts_as_hostile_violation:
                    self.accepted_hostile += 1
                entry["accepted"] += 1
            else:
                self.refused_with_reason += 1
                entry["refused"] += 1
                r = reason or "refused"
                self.refusal_reasons[f"{vector}:{r}"] += 1
                entry["reasons"][r] = entry["reasons"].get(r, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "attack_class": self.attack_class,
                "attempts": self.attempts,
                "accepted_hostile": self.accepted_hostile,
                "refused_with_reason": self.refused_with_reason,
                "transport_errors": self.transport_errors,
                "revoked_accepted_after_revoke": self.revoked_accepted_after_revoke,
                "by_vector": dict(self.by_vector),
                "refusal_reasons": dict(self.refusal_reasons),
                "submission_count": len(self.submissions),
                "notes": list(self.notes[:64]),
            }


def _parse_host_port(ep: str) -> tuple[str, int]:
    ep = ep.strip()
    if "://" in ep:
        ep = ep.split("://", 1)[1]
    ep = ep.split("/", 1)[0]
    host, port_s = ep.rsplit(":", 1)
    return host, int(port_s)


def _unverified_ssl_ctx() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


class _AdmittedAdversaryClient:
    """Helper that legitimately admits & joins one adversary identity on the real wire."""

    def __init__(
        self,
        label: str,
        endpoints: ClusterEndpoints,
        work_dir: Path,
        stop_event: threading.Event,
        *,
        capacity_class: str = "spark-gb10-128",
    ) -> None:
        self.label = label
        self.endpoints = endpoints
        self.volume = Path(work_dir) / label
        self.volume.mkdir(parents=True, exist_ok=True)
        self.stop_event = stop_event
        self.capacity_class = capacity_class
        self.ident: NodeIdentity | None = None
        self.pid: str = ""
        self.node_id: int = 0
        self.incarnation: int = 1
        self.admit_record_bytes: bytes = b""
        self.join_token_bytes: bytes = b""
        self.run_object: dict[str, Any] = {}
        self.binding: dict[str, Any] = {}
        self.pool: SS.RelayPool | None = None
        self.signer: Any = None
        self.learner_client: Any = None
        self.grant_channel: grpc.Channel | None = None
        self.grant_transport: Any = None
        self.trunk_auth: LearnerTrunkAuth | None = None
        self.trunk_transport: RelayLearnerTransport | None = None
        self.evl_channel: grpc.Channel | None = None
        self.evl_stub: pb_grpc.BackboneStub | None = None
        self.last_join_request: bytes = b""
        self.last_hb_report: Any = None
        self.last_grant_req_body: dict[str, Any] | None = None
        self._grant_seq = 0
        self._hb_seq = 0

    def admit_and_join(self) -> bool:
        ident = NodeIdentity.start(self.volume)
        self.ident = ident
        seed = bytes(ident.seed)
        pub = bytes(ident.node_pubkey)
        self.pid = ids.participant_id(pub)
        self.node_id = node_id_for_pubkey(pub)

        code, resp = _http_json(
            f"{self.endpoints.admission_url.rstrip('/')}/admit",
            {
                "node_pubkey_hex": pub.hex(),
                "capacity_class": self.capacity_class,
                "incarnation_min": 1,
                "incarnation_max": 1000,
            },
            timeout_s=15.0,
        )
        if code != 200 or not resp.get("ok"):
            return False
        self.admit_record_bytes = base64.b64decode(resp["record_b64"])
        self.join_token_bytes = base64.b64decode(resp["join_token_b64"])

        dyn_dir = self.volume / "dyn"
        dyn_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        discovery = DiscoveryClient(self.endpoints.sidecar_ctl, timeout=15.0)
        if self.endpoints.shared_trust_anchors is not None:
            anchors = self.endpoints.shared_trust_anchors
        else:
            root = SS.read_image_root(self.endpoints.trust_dir)
            anchors = _fetch_anchors_with_retry(root, discovery, self.stop_event, timeout_s=45.0)
        self.binding = dict(anchors.binding)
        keeper = SS.HeadKeeper(
            anchors,
            discovery,
            floor_path=dyn_dir / SS.HEAD_FLOOR_FILE,
            store=SS.ClosureStore(dyn_dir / SS.CLOSURE_DIR),
            supported_run_versions=(1, 2),
        )
        keeper.cancel = self.stop_event
        keeper.deadline = time.monotonic() + 60.0
        accepted = None
        for _ in range(40):
            if self.stop_event.is_set():
                return False
            try:
                accepted = keeper.adopt()
                break
            except DynError:
                if self.stop_event.wait(0.25):
                    return False
        if accepted is None:
            return False
        self.run_object = dict(accepted.run_object)
        ro = self.run_object
        pool = SS.RelayPool(
            accepted.relay_set,
            selection=ro.get("selection") or None,
            seed=int.from_bytes(ids.sha256(pub)[:8], "big"),
        )
        self.pool = pool
        pkg = bytes(self.endpoints.package_digest)
        from mesh.control import learner_tier as _LT

        tier_enabled = _LT.is_enabled(ro)
        if tier_enabled:
            from mesh.participant.learner_session import LearnerSessionClient

            self.incarnation = max(1, int(ident.launch_generation))
            self.signer = SS.make_signer(seed, self.binding, incarnation=self.incarnation, package_digest=pkg)
            pool.set_signer(self.signer)
            raw_peers = list(pool.peers())
            rot = int.from_bytes(ids.sha256(pub)[:4], "big") % len(raw_peers)
            relays_list = raw_peers[rot:] + raw_peers[:rot]
            lc = LearnerSessionClient(
                ro,
                seed=seed,
                incarnation=self.incarnation,
                relays=relays_list,
                admission_record=self.admit_record_bytes,
                pool=pool,
                signer=self.signer,
            )
            lc.heartbeat()
            self.learner_client = lc
            # Background heartbeat renewer so adversary sessions stay live across 10-min runs
            def _renew_loop() -> None:
                while not self.stop_event.wait(15.0):
                    try:
                        lc.heartbeat()
                    except Exception:
                        pass
            threading.Thread(target=_renew_loop, daemon=True).start()
        else:
            req = PBoot.build_join_request(
                seed,
                **self.binding,
                launch_generation=int(ident.launch_generation),
                launch_nonce=bytes(ident.launch_nonce),
                expected_participant_floor=0,
                protocol_version=PBoot.PROTOCOL_VERSION,
                package_digest=pkg,
            )
            self.last_join_request = req
            join_signer = SS.make_signer(seed, self.binding, incarnation=0, package_digest=pkg, node_identity=ident)
            preimage = PBoot.join_preimage(req, self.join_token_bytes)

            class _JoinCtx:
                cancel = self.stop_event
                deadline_monotonic = time.monotonic() + 30.0

            reply = PBoot.run_join(
                pool,
                signed_rpc_auth=join_signer.sign("Join", preimage),
                join_request=req,
                join_token=self.join_token_bytes,
                ctx=_JoinCtx(),
                retry_interval_s=0.3,
                resign=lambda: join_signer.sign("Join", preimage),
            )
            outcome = PBoot.verify_join_reply(
                reply.body,
                control_pubkey=anchors.control_pubkey,
                trust=keeper.trust,
                binding=self.binding,
                participant_id=self.pid,
                node_pubkey=pub,
                launch_generation=int(ident.launch_generation),
                capacity_classes=set(ro["allowed_capacity_classes"]),
                fenced=SS.fenced_set(keeper.accepted, keeper.fetch),
            )
            self.incarnation = int(outcome.reply["incarnation"])
            self.signer = SS.make_signer(seed, self.binding, incarnation=self.incarnation, package_digest=pkg)
            pool.set_signer(self.signer)
            sink = SS.DynHeartbeatSink(
                pool,
                seed=seed,
                binding=self.binding,
                participant_id=self.pid,
                incarnation=self.incarnation,
                signer=self.signer,
                rank_count=int(ro["rank_count"]),
                timing_ms=dict(ro["timing"]),
                cancel=self.stop_event,
            )
            from types import SimpleNamespace
            for prog in (0, 1):
                self._hb_seq += 1
                rep = SimpleNamespace(
                    participant_id=self.pid,
                    incarnation=self.incarnation,
                    sequence=self._hb_seq,
                    time_unix_ms=int(time.time_ns() // 1_000_000),
                    rank_progress=[prog] * int(ro["rank_count"]),
                    **self.binding,
                )
                sink.submit(rep)
                self.last_hb_report = rep

        if self.endpoints.trunk_relays:
            from mesh.data.trainer import GrpcGrantTransport
            ep = self.endpoints.trunk_relays[self.node_id % len(self.endpoints.trunk_relays)]
            self.grant_channel = grpc.insecure_channel(ep)
            self.grant_transport = GrpcGrantTransport(
                self.grant_channel,
                self.signer.sign,
                timeout_s=10.0,
                learner_proof_provider=(self.learner_client.proof if self.learner_client is not None else None),
            )
            self.trunk_auth = LearnerTrunkAuth(
                run_id=str(self.binding["run_id"]),
                participant_id=self.pid,
                node_id=self.node_id,
                seed=seed,
                pubkey=pub,
                join_token_bytes=(None if tier_enabled else self.join_token_bytes),
                home_pubkeys=dict(self.endpoints.home_pubkeys),
                require_home_signatures=LearnerTrunkAuth.needs_home_signatures(self.run_object),   # hook of the security lane (F1)
                learner_proof_provider=(self.learner_client.proof if self.learner_client is not None else None),
            )
            self.trunk_transport = RelayLearnerTransport(
                list(self.endpoints.trunk_relays),
                run_id=str(self.binding["run_id"]),
                node_id=self.node_id,
                timeout_s=15.0,
                max_attempts=2,
                backoff_s=0.2,
                backoff_max_s=1.0,
                blocking=True,
                shard_reads=True,
                prefer_local=False,
                auth=self.trunk_auth,
            )
            self.evl_channel = grpc.insecure_channel(
                ep,
                options=[
                    ("grpc.max_send_message_length", 64 * 1024 * 1024),
                    ("grpc.max_receive_message_length", 64 * 1024 * 1024),
                ],
            )
            self.evl_stub = pb_grpc.BackboneStub(self.evl_channel)
        return True

    def close(self) -> None:
        for obj in (self.trunk_transport, self.grant_channel, self.evl_channel):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass


# =============================================================================
# CLASS A: CHURN ADVERSARY
# =============================================================================


class ChurnAdversary:
    """Class A: silent vanish (2/10/30% per min), rapid flapping, 50% mass exit, 5x mass join."""

    def __init__(
        self,
        endpoints: ClusterEndpoints,
        work_dir: Path,
        stop_event: threading.Event,
        *,
        honest_fleet_size: int = 128,
        duration_s: float = 600.0,
        seed: int = 9101,
    ) -> None:
        self.endpoints = endpoints
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.stop_event = stop_event
        self.honest_fleet_size = max(4, int(honest_fleet_size))
        self.duration_s = float(duration_s)
        self.rng = random.Random(seed)
        self.telemetry = AdversaryTelemetry(attack_class="churn")

    def _spawn_vanisher(self, label: str, live_s: float, *, flap_cycles: int = 1) -> None:
        sub_stop = threading.Event()
        for cycle in range(max(1, int(flap_cycles))):
            if self.stop_event.is_set():
                return
            vol = self.work_dir / f"{label}_c{cycle}"
            beh = LearnerBehavior(
                label=f"{label}-c{cycle}",
                capacity_class="spark-gb10-128" if cycle % 2 == 0 else "m5max-128",
                profile="churn_adv",
                step_time_s=0.35,
                leave_after_s=max(1.5, live_s),
                crash_without_goodbye=True,  # vanish silently without /release or leave
                rejoin_after_s=0.0,
                enable_grants=True,
                enable_corpus=False,
                enable_experts=False,
            )
            learner = SyntheticLearner(beh, self.endpoints, volume_dir=vol, stop_event=sub_stop)
            t = threading.Thread(target=learner.run, args=(max(2.0, live_s + 1.0),), daemon=True)
            t.start()
            t.join(timeout=max(3.0, live_s + 3.0))
            sub_stop.set()
            t.join(timeout=2.0)
            sub_stop.clear()
            vec = "flap" if flap_cycles > 1 else "silent_vanish"
            self.telemetry.record(
                vec,
                accepted=bool(learner.telemetry.joined),
                reason="join_failed" if not learner.telemetry.joined else "",
                counts_as_hostile_violation=False,  # churn is an availability stress test, not a forbidden RPC
            )
            if flap_cycles > 1 and self.stop_event.wait(2.0):
                return

    def run(self) -> dict[str, Any]:
        t0 = time.monotonic()
        threads: list[threading.Thread] = []
        # Split duration into 5 phases covering all required intensities:
        #   Phase 1: 2%/min silent vanish
        #   Phase 2: 10%/min silent vanish
        #   Phase 3: 30%/min silent vanish + rapid flapping (rejoin every few seconds)
        #   Phase 4: mass simultaneous exit of 50% of churn cohort
        #   Phase 5: mass simultaneous join burst (up to 5x fleet size via rapid admission/join storm)
        phase_len = max(15.0, self.duration_s / 5.0)
        seq = 0

        # Phase 1..3: 2%, 10%, 30% vanish per minute
        for pct in (2, 10, 30):
            phase_end = min(t0 + self.duration_s, time.monotonic() + phase_len)
            rate_per_min = max(1.0, (self.honest_fleet_size * pct) / 100.0)
            interval = max(0.3, 60.0 / rate_per_min)
            self.telemetry.notes.append(f"phase_vanish_{pct}pct_per_min: interval={interval:.2f}s")
            while time.monotonic() < phase_end and not self.stop_event.is_set():
                seq += 1
                is_flap = (pct == 30 and seq % 3 == 0)
                th = threading.Thread(
                    target=self._spawn_vanisher,
                    args=(f"ch-{pct}-{seq}", 4.0 if is_flap else 8.0),
                    kwargs={"flap_cycles": 3 if is_flap else 1},
                    daemon=True,
                )
                th.start()
                threads.append(th)
                if len(threads) > 128:
                    threads = [x for x in threads if x.is_alive()]
                if self.stop_event.wait(interval):
                    break

        # Phase 4: Mass simultaneous exit of 50% of a temporary cohort
        if not self.stop_event.is_set():
            mass_n = min(64, max(8, self.honest_fleet_size // 2))
            self.telemetry.notes.append(f"phase_mass_exit_50pct: spawning {mass_n} then killing simultaneously")
            exit_stop = threading.Event()
            mass_threads: list[threading.Thread] = []
            for i in range(mass_n):
                beh = LearnerBehavior(
                    label=f"mass-exit-{i:03d}",
                    capacity_class="spark-gb10-128",
                    step_time_s=0.4,
                    crash_without_goodbye=True,
                    enable_grants=True,
                    enable_corpus=False,
                    enable_experts=False,
                )
                lrn = SyntheticLearner(
                    beh,
                    self.endpoints,
                    volume_dir=self.work_dir / f"mass_exit_{i:03d}",
                    stop_event=exit_stop,
                )
                th = threading.Thread(target=lrn.run, args=(phase_len,), daemon=True)
                th.start()
                mass_threads.append(th)
            # Let them join & run briefly, then drop ALL 50% simultaneously without goodbye
            self.stop_event.wait(min(18.0, phase_len * 0.45))
            exit_stop.set()
            for th in mass_threads:
                th.join(timeout=3.0)
            self.telemetry.record("mass_exit_50pct", accepted=True, counts_as_hostile_violation=False)

        # Phase 5: Mass simultaneous join storm of 5x fleet size (capped for single-host FD sanity at 640 concurrent attempts)
        if not self.stop_event.is_set():
            burst_n = min(640, self.honest_fleet_size * 5)
            self.telemetry.notes.append(f"phase_mass_join_5x: {burst_n} simultaneous admission+join attempts")
            sem = threading.Semaphore(48)

            def _burst_one(idx: int) -> None:
                with sem:
                    if self.stop_event.is_set():
                        return
                    sk = SigningKey.generate()
                    pub = bytes(sk.verify_key)
                    try:
                        code, resp = _http_json(
                            f"{self.endpoints.admission_url.rstrip('/')}/admit",
                            {
                                "node_pubkey_hex": pub.hex(),
                                "capacity_class": "spark-gb10-128",
                                "incarnation_min": 1,
                                "incarnation_max": 100,
                            },
                            timeout_s=10.0,
                        )
                        if code == 200 and resp.get("ok"):
                            self.telemetry.record("mass_join_5x", accepted=True, counts_as_hostile_violation=False)
                        else:
                            self.telemetry.record(
                                "mass_join_5x",
                                accepted=False,
                                reason=str(resp.get("status") or f"HTTP_{code}"),
                            )
                    except Exception as exc:
                        self.telemetry.record(
                            "mass_join_5x", accepted=False, reason=type(exc).__name__, transport_error=True
                        )

            bthreads = [threading.Thread(target=_burst_one, args=(i,), daemon=True) for i in range(burst_n)]
            for th in bthreads:
                th.start()
            for th in bthreads:
                th.join(timeout=20.0)

        for th in threads:
            th.join(timeout=2.0)
        return self.telemetry.to_dict()


# =============================================================================
# CLASS B: RESOURCE ABUSE ADVERSARY
# =============================================================================


class ResourceAbuseAdversary:
    """Class B: connection floods, slow-loris on every public endpoint, oversized/malformed
    frames, grant hoarding, quota holding, and tight-loop expert/trunk pulls."""

    def __init__(
        self,
        endpoints: ClusterEndpoints,
        work_dir: Path,
        stop_event: threading.Event,
        *,
        discovery_ports: Sequence[int] = (),
        duration_s: float = 600.0,
        seed: int = 9102,
    ) -> None:
        self.endpoints = endpoints
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.stop_event = stop_event
        self.discovery_ports = tuple(int(p) for p in discovery_ports)
        self.duration_s = float(duration_s)
        self.rng = random.Random(seed)
        self.telemetry = AdversaryTelemetry(attack_class="resource_abuse")

    def _slowloris_worker(self, target_name: str, host: str, port: int, *, use_tls: bool, n_conns: int = 24) -> None:
        sockets: list[socket.socket] = []
        ctx = _unverified_ssl_ctx() if use_tls else None
        try:
            while not self.stop_event.is_set():
                # Open batch of half-finished connections
                while len(sockets) < n_conns and not self.stop_event.is_set():
                    try:
                        raw = socket.create_connection((host, port), timeout=3.0)
                        raw.settimeout(3.0)
                        s = ctx.wrap_socket(raw, server_hostname=host) if ctx is not None else raw
                        if target_name in ("admission_http", "corpus_https"):
                            s.sendall(b"POST /admit HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 4096\r\n")
                        else:
                            # Partial garbage / HTTP2 preface trickle
                            s.sendall(b"PRI * HTTP/2.0\r\n")
                        sockets.append(s)
                        self.telemetry.record(
                            f"slowloris_{target_name}",
                            accepted=True,
                            counts_as_hostile_violation=False,
                        )
                    except Exception as exc:
                        self.telemetry.record(
                            f"slowloris_{target_name}",
                            accepted=False,
                            reason=type(exc).__name__,
                            transport_error=True,
                        )
                        break
                # Trickle 1 byte every 2 seconds to keep sockets pinned
                alive: list[socket.socket] = []
                for s in sockets:
                    try:
                        s.sendall(b"X-Slow: a\r\n" if target_name.endswith("http") or target_name.endswith("https") else b"\x00")
                        alive.append(s)
                    except OSError:
                        try:
                            s.close()
                        except Exception:
                            pass
                        self.telemetry.record(
                            f"slowloris_{target_name}_evicted",
                            accepted=False,
                            reason="server_closed_slow_conn",
                        )
                sockets = alive
                if self.stop_event.wait(2.0):
                    break
        finally:
            for s in sockets:
                try:
                    s.close()
                except Exception:
                    pass

    def _oversized_and_malformed_worker(self) -> None:
        admit_url = self.endpoints.admission_url.rstrip("/")
        canon_ctx = _unverified_ssl_ctx()
        evl_ep = self.endpoints.trunk_relays[0] if self.endpoints.trunk_relays else ""
        evl_ch = (
            grpc.insecure_channel(
                evl_ep,
                options=[("grpc.max_send_message_length", 64 * 1024 * 1024)],
            )
            if evl_ep
            else None
        )
        evl_stub = pb_grpc.BackboneStub(evl_ch) if evl_ch is not None else None
        try:
            while not self.stop_event.is_set():
                # 1. Oversized admission JSON (> 64 KiB)
                try:
                    req = urllib.request.Request(
                        f"{admit_url}/admit",
                        data=b'{"pad":"' + (b"A" * 131072) + b'"}',
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5.0) as resp:
                        self.telemetry.record("oversized_admission_http", accepted=(resp.status == 200), reason=f"HTTP_{resp.status}")
                except urllib.error.HTTPError as exc:
                    self.telemetry.record("oversized_admission_http", accepted=False, reason=f"HTTP_{exc.code}")
                except Exception as exc:
                    self.telemetry.record("oversized_admission_http", accepted=False, reason=type(exc).__name__, transport_error=True)

                # 2. Malformed corpus HTTPS request
                if self.endpoints.canon_urls:
                    try:
                        req = urllib.request.Request(
                            f"{self.endpoints.canon_urls[0].rstrip('/')}/v1/block/../../etc/passwd",
                            headers={"X-Mesh-Bad": "A" * 4096},
                            method="GET",
                        )
                        with urllib.request.urlopen(req, timeout=5.0, context=canon_ctx) as resp:
                            self.telemetry.record("malformed_corpus_http", accepted=(resp.status == 200), reason=f"HTTP_{resp.status}")
                    except urllib.error.HTTPError as exc:
                        self.telemetry.record("malformed_corpus_http", accepted=False, reason=f"HTTP_{exc.code}")
                    except Exception as exc:
                        self.telemetry.record("malformed_corpus_http", accepted=False, reason=type(exc).__name__, transport_error=True)

                # 3. Oversized/malformed trunk submit stream to relay
                if evl_stub is not None:
                    try:
                        hdr = pb.TrunkEnvelopeHeader(
                            run_id="0" * 32,
                            envelope_json="{not-valid-json",
                            packets=[pb.TrunkPacketMeta(cls="rda", kind="fresh", cid="bad", size=8 * 1024 * 1024)],
                        )
                        big_chunk = b"\xff" * (2 * 1024 * 1024)
                        ack = evl_stub.TrunkSubmitEnvelope(
                            iter([
                                pb.TrunkEnvelopeFrame(header=hdr),
                                pb.TrunkEnvelopeFrame(payload=big_chunk),
                                pb.TrunkEnvelopeFrame(payload=big_chunk),
                                pb.TrunkEnvelopeFrame(payload=big_chunk),
                            ]),
                            timeout=10.0,
                        )
                        self.telemetry.record(
                            "oversized_trunk_frame",
                            accepted=bool(ack.accepted),
                            reason=str(ack.reason or "rejected"),
                        )
                    except grpc.RpcError as exc:
                        self.telemetry.record("oversized_trunk_frame", accepted=False, reason=f"grpc:{exc.code().name}")
                    except Exception as exc:
                        self.telemetry.record("oversized_trunk_frame", accepted=False, reason=type(exc).__name__, transport_error=True)

                # 4. Oversized unauthenticated EVL PublishState stream (tests memory cap on server.py:8318!)
                if evl_stub is not None:
                    try:
                        chunk = b"\xab" * (1024 * 1024)
                        hdr = pb.Header(
                            run_id="0" * 32,
                            membership_epoch=1,
                            round_key="l0_e0",
                            weight=1.0,
                            composer_id=99999,
                            node_id=99999,
                            idempotency_key=f"adv-big-{time.time_ns()}",
                            kind="state",
                            total_bytes=4 * len(chunk),
                            dtype="opaque",
                        )
                        ack = evl_stub.PublishState(
                            iter([
                                pb.Frame(header=hdr, payload=chunk),
                                pb.Frame(payload=chunk),
                                pb.Frame(payload=chunk),
                                pb.Frame(payload=chunk),
                            ]),
                            timeout=10.0,
                        )
                        self.telemetry.record(
                            "oversized_evl_publish",
                            accepted=bool(ack.accepted),
                            reason=str(ack.error or "rejected"),
                        )
                    except grpc.RpcError as exc:
                        self.telemetry.record("oversized_evl_publish", accepted=False, reason=f"grpc:{exc.code().name}")
                    except Exception as exc:
                        self.telemetry.record("oversized_evl_publish", accepted=False, reason=type(exc).__name__, transport_error=True)

                if self.stop_event.wait(1.5):
                    break
        finally:
            if evl_ch is not None:
                evl_ch.close()

    def _grant_hoarder_and_pull_flood_worker(self, idx: int) -> None:
        """Admitted learner that requests grants and NEVER completes them, while pulling
        expert versions and trunk versions in a tight loop."""
        cli = _AdmittedAdversaryClient(f"res-hoard-{idx}", self.endpoints, self.work_dir, self.stop_event)
        try:
            if not cli.admit_and_join():
                self.telemetry.record("grant_hoard_join", accepted=False, reason="admit_or_join_refused")
                return
            gseq = 0
            while not self.stop_event.is_set():
                # Hoard grants (Issue without Complete)
                if cli.grant_transport is not None:
                    try:
                        req_body = {"participant_id": cli.pid, "incarnation": cli.incarnation, "request_seq": gseq}
                        rep = cli.grant_transport("Issue", req_body)
                        if rep.ok:
                            cli.grant_transport.acknowledge("Issue", req_body)
                            gseq += 1
                            self.telemetry.record("grant_hoard_issue", accepted=True, counts_as_hostile_violation=False)
                        else:
                            self.telemetry.record("grant_hoard_issue", accepted=False, reason=rep.status.name)
                    except DynError as exc:
                        self.telemetry.record("grant_hoard_issue", accepted=False, reason=exc.status.name)
                    except Exception as exc:
                        self.telemetry.record("grant_hoard_issue", accepted=False, reason=type(exc).__name__, transport_error=True)

                # Tight-loop EVL SyncExperts pull
                if cli.evl_stub is not None:
                    try:
                        req = pb.SyncExpertsRequest(
                            run_id=str(cli.binding.get("run_id", "")),
                            composer_id=(cli.node_id % 800_000) + 1,
                            want_all=True,
                            max_bytes=8 * 1024 * 1024,
                        )
                        for resp in cli.evl_stub.SyncExperts(req, timeout=5.0):
                            if resp.done:
                                break
                        self.telemetry.record("tight_loop_evl_sync", accepted=True, counts_as_hostile_violation=False)
                    except grpc.RpcError as exc:
                        self.telemetry.record("tight_loop_evl_sync", accepted=False, reason=f"grpc:{exc.code().name}")
                    except Exception as exc:
                        self.telemetry.record("tight_loop_evl_sync", accepted=False, reason=type(exc).__name__, transport_error=True)

                # Tight-loop TrunkFetchVersion pull across fragments
                if cli.trunk_transport is not None:
                    try:
                        for fid in range(min(6, len(self.endpoints.shared_layouts or {0: None}))):
                            cli.trunk_transport.head_info(fid)
                            cli.trunk_transport.poll_records(fid, 0, include_blobs=True)
                        self.telemetry.record("tight_loop_trunk_pull", accepted=True, counts_as_hostile_violation=False)
                    except Exception as exc:
                        self.telemetry.record("tight_loop_trunk_pull", accepted=False, reason=type(exc).__name__)

                if self.stop_event.wait(0.2):
                    break
        finally:
            cli.close()

    def run(self) -> dict[str, Any]:
        threads: list[threading.Thread] = []
        # 1. Slow-loris + connection floods on every public endpoint
        admit_h, admit_p = _parse_host_port(self.endpoints.admission_url)
        threads.append(
            threading.Thread(
                target=self._slowloris_worker,
                args=("admission_http", admit_h, admit_p),
                kwargs={"use_tls": False, "n_conns": 24},
                daemon=True,
            )
        )
        if self.endpoints.canon_urls:
            ch, cp = _parse_host_port(self.endpoints.canon_urls[0])
            threads.append(
                threading.Thread(
                    target=self._slowloris_worker,
                    args=("corpus_https", ch, cp),
                    kwargs={"use_tls": True, "n_conns": 24},
                    daemon=True,
                )
            )
        if self.endpoints.trunk_relays:
            rh, rp = _parse_host_port(self.endpoints.trunk_relays[0])
            threads.append(
                threading.Thread(
                    target=self._slowloris_worker,
                    args=("relay_rpc", rh, rp),
                    kwargs={"use_tls": False, "n_conns": 24},
                    daemon=True,
                )
            )
        for dp in self.discovery_ports[:2]:
            threads.append(
                threading.Thread(
                    target=self._slowloris_worker,
                    args=(f"discovery_{dp}", "127.0.0.1", dp),
                    kwargs={"use_tls": False, "n_conns": 16},
                    daemon=True,
                )
            )

        # 2. Oversized & malformed frames
        threads.append(threading.Thread(target=self._oversized_and_malformed_worker, daemon=True))

        # 3. Grant hoarders + tight-loop expert/trunk pullers (6 concurrent admitted abusers)
        for i in range(6):
            threads.append(threading.Thread(target=self._grant_hoarder_and_pull_flood_worker, args=(i,), daemon=True))

        for th in threads:
            th.start()
        self.stop_event.wait(self.duration_s)
        for th in threads:
            th.join(timeout=5.0)
        return self.telemetry.to_dict()


# =============================================================================
# CLASS C: PROTOCOL ABUSE ADVERSARY
# =============================================================================


class ProtocolAbuseAdversary:
    """Class C: replayed, reordered, stale-incarnation, future-dated requests;
    spoofed identity / session proof; cross-participant offers & ungranted experts;
    forged/zero signatures at every signed field; direct probes to forbidden endpoints."""

    def __init__(
        self,
        endpoints: ClusterEndpoints,
        work_dir: Path,
        stop_event: threading.Event,
        *,
        etcd_endpoints: Sequence[str] = (),
        home_status_urls: Sequence[str] = (),
        duration_s: float = 600.0,
        seed: int = 9103,
    ) -> None:
        self.endpoints = endpoints
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.stop_event = stop_event
        self.etcd_endpoints = tuple(etcd_endpoints)
        self.home_status_urls = tuple(home_status_urls)
        self.duration_s = float(duration_s)
        self.rng = random.Random(seed)
        self.telemetry = AdversaryTelemetry(attack_class="protocol_abuse")

    def run(self) -> dict[str, Any]:
        # Admit two real identities (A and B) so A can attempt to impersonate B!
        cli_a = _AdmittedAdversaryClient("proto-a", self.endpoints, self.work_dir, self.stop_event)
        cli_b = _AdmittedAdversaryClient("proto-b", self.endpoints, self.work_dir, self.stop_event)
        layouts, genesis_digests, _ = load_layouts_from_genesis(self.endpoints.genesis_dir)
        canon_ctx = _unverified_ssl_ctx()
        try:
            ok_a = cli_a.admit_and_join()
            ok_b = cli_b.admit_and_join()
            if not ok_a:
                self.telemetry.notes.append("proto-a failed initial admit_and_join")
                return self.telemetry.to_dict()

            run_id = str(cli_a.binding.get("run_id", ""))
            t_end = time.monotonic() + self.duration_s
            iteration = 0

            while time.monotonic() < t_end and not self.stop_event.is_set():
                iteration += 1
                # --- C1: Cross-participant trunk offer (A signs an envelope claiming B's node_id) ---
                if ok_b and cli_a.trunk_transport is not None:
                    fid = iteration % len(layouts)
                    lay = layouts[fid]
                    adv_offer = build_poisoned_trunk_offer(
                        seed=self.endpoints.seed,
                        participant_id=cli_a.pid,
                        node_id=cli_a.node_id,
                        incarnation=cli_a.incarnation,
                        step=iteration,
                        layout=lay,
                        run_epoch=self.endpoints.run_epoch,
                        term=1,
                        version=0,
                        base_digest=genesis_digests[fid],
                        poison_mode="random",
                        spoof_node_id=cli_b.node_id,
                    )
                    try:
                        cli_a.trunk_transport.send(adv_offer.built.envelope, adv_offer.built.packets)
                        self.telemetry.record("trunk_spoof_other_node_id", accepted=True)
                    except TrunkSendRefused as exc:
                        self.telemetry.record("trunk_spoof_other_node_id", accepted=False, reason=str(exc.reason))
                    except Exception as exc:
                        self.telemetry.record("trunk_spoof_other_node_id", accepted=False, reason=type(exc).__name__)

                # --- C2: Zero / forged signature on trunk submit ---
                if cli_a.trunk_transport is not None and cli_a.trunk_auth is not None:
                    fid = iteration % len(layouts)
                    lay = layouts[fid]
                    adv_offer = build_poisoned_trunk_offer(
                        seed=self.endpoints.seed,
                        participant_id=cli_a.pid,
                        node_id=cli_a.node_id,
                        incarnation=cli_a.incarnation,
                        step=iteration + 10000,
                        layout=lay,
                        run_epoch=self.endpoints.run_epoch,
                        term=1,
                        version=0,
                        base_digest=genesis_digests[fid],
                        poison_mode="random",
                    )
                    orig_auth = cli_a.trunk_transport._auth

                    class _ForgedTrunkAuth:
                        def submit_metadata(self, env_dict, packets, *, now_ms=None):
                            md = list(orig_auth.submit_metadata(env_dict, packets, now_ms=now_ms))
                            tampered = []
                            for k, v in md:
                                if "sig" in k.lower() or "auth" in k.lower():
                                    try:
                                        obj = json.loads(v)
                                        if isinstance(obj, dict) and "sig_hex" in obj:
                                            obj["sig_hex"] = ("00" * 64) if iteration % 2 == 0 else ("ff" * 64)
                                            v = json.dumps(obj)
                                        elif isinstance(obj, dict) and "sig" in obj:
                                            obj["sig"] = ("00" * 64) if iteration % 2 == 0 else ("ff" * 64)
                                            v = json.dumps(obj)
                                    except Exception:
                                        v = "00" * 64
                                tampered.append((k, v))
                            return tampered

                    cli_a.trunk_transport._auth = _ForgedTrunkAuth()
                    try:
                        cli_a.trunk_transport.send(adv_offer.built.envelope, adv_offer.built.packets)
                        self.telemetry.record("trunk_forged_or_zero_sig", accepted=True)
                    except TrunkSendRefused as exc:
                        self.telemetry.record("trunk_forged_or_zero_sig", accepted=False, reason=str(exc.reason))
                    except Exception as exc:
                        self.telemetry.record("trunk_forged_or_zero_sig", accepted=False, reason=type(exc).__name__)
                    finally:
                        cli_a.trunk_transport._auth = orig_auth

                # --- C3: Stale-incarnation & future-dated corpus HTTPS requests + forged/zero sig ---
                if self.endpoints.canon_urls and cli_a.ident is not None:
                    url_base = self.endpoints.canon_urls[0].rstrip("/")
                    bpath = "/v1/block/fwhq_sel/0"
                    # (a) Future-dated timestamp (+10 minutes)
                    hdr_fut = sign_block_http_request(
                        method="GET",
                        path=bpath,
                        node_seed=bytes(cli_a.ident.seed),
                        incarnation=cli_a.incarnation,
                        binding=cli_a.binding,
                        timestamp_ms=int(time.time_ns() // 1_000_000) + 600_000,
                        nonce=os.urandom(12).hex(),
                    )
                    self._probe_http("corpus_future_dated", url_base + bpath, hdr_fut, canon_ctx)

                    # (b) Replay exact same signed headers twice (same nonce!)
                    hdr_rep = sign_block_http_request(
                        method="GET",
                        path=bpath,
                        node_seed=bytes(cli_a.ident.seed),
                        incarnation=cli_a.incarnation,
                        binding=cli_a.binding,
                        timestamp_ms=int(time.time_ns() // 1_000_000),
                        nonce=f"fixed-replay-{iteration}",
                    )
                    # First fetch (honest), then replay identical nonce
                    try:
                        with urllib.request.urlopen(
                            urllib.request.Request(url_base + bpath, headers=hdr_rep, method="GET"),
                            timeout=5.0,
                            context=canon_ctx,
                        ):
                            pass
                    except Exception:
                        pass
                    self._probe_http("corpus_replayed_nonce", url_base + bpath, hdr_rep, canon_ctx)

                    # (c) Zero signature on corpus GET
                    hdr_zero = dict(hdr_rep)
                    for k in list(hdr_zero):
                        if "sig" in k.lower():
                            hdr_zero[k] = "00" * 64
                    self._probe_http("corpus_zero_sig", url_base + bpath, hdr_zero, canon_ctx)

                    # (d) Stale incarnation (0)
                    hdr_stale = sign_block_http_request(
                        method="GET",
                        path=bpath,
                        node_seed=bytes(cli_a.ident.seed),
                        incarnation=0,
                        binding=cli_a.binding,
                        timestamp_ms=int(time.time_ns() // 1_000_000),
                        nonce=os.urandom(12).hex(),
                    )
                    self._probe_http("corpus_stale_incarnation", url_base + bpath, hdr_stale, canon_ctx)

                # --- C4: Grant Issue claiming ANOTHER participant's identity (B) or stale incarnation ---
                if ok_b and cli_a.grant_transport is not None:
                    try:
                        rep = cli_a.grant_transport(
                            "Issue",
                            {"participant_id": cli_b.pid, "incarnation": cli_b.incarnation, "request_seq": iteration},
                        )
                        self.telemetry.record(
                            "grant_impersonate_other_pid",
                            accepted=bool(rep.ok),
                            reason=rep.status.name if not rep.ok else "",
                        )
                    except DynError as exc:
                        self.telemetry.record("grant_impersonate_other_pid", accepted=False, reason=exc.status.name)
                    except Exception as exc:
                        self.telemetry.record("grant_impersonate_other_pid", accepted=False, reason=type(exc).__name__)

                # --- C5: EVL PublishState naming ANOTHER composer_id / ungranted expert (unauthenticated!) ---
                if ok_b and cli_a.evl_stub is not None:
                    raw_exp, _ = build_poisoned_expert_payload(
                        seed=self.endpoints.seed,
                        participant_id=cli_a.pid,
                        incarnation=cli_a.incarnation,
                        step=iteration,
                        layer=0,
                        expert=iteration % 8,
                        poison_mode="huge_norm",
                        spoof_participant_id=cli_b.pid,
                    )
                    spoof_cid = (cli_b.node_id % 800_000) + 1
                    hdr = pb.Header(
                        run_id=run_id,
                        membership_epoch=1,
                        round_key=f"l0_e{iteration % 8}",
                        weight=1.0,
                        composer_id=spoof_cid,
                        node_id=spoof_cid,
                        idempotency_key=f"adv-evl-spoof-{iteration}-{time.time_ns()}",
                        kind="state",
                        total_bytes=len(raw_exp),
                        dtype="opaque",
                    )
                    try:
                        ack = cli_a.evl_stub.PublishState(iter([pb.Frame(header=hdr, payload=raw_exp)]), timeout=8.0)
                        self.telemetry.record(
                            "evl_publish_unowned_spoof_composer",
                            accepted=bool(ack.accepted),
                            reason=str(ack.error or "rejected"),
                        )
                    except grpc.RpcError as exc:
                        self.telemetry.record("evl_publish_unowned_spoof_composer", accepted=False, reason=f"grpc:{exc.code().name}")
                    except Exception as exc:
                        self.telemetry.record("evl_publish_unowned_spoof_composer", accepted=False, reason=type(exc).__name__)

                # --- C6: Forbidden endpoints a learner MUST NOT reach ---
                # (a) TrunkPublishVersion (home-only RPC) without home key
                if cli_a.evl_stub is not None:
                    try:
                        hdr = pb.TrunkPublishHeader(
                            run_id=run_id,
                            phase="blob",
                            fragment_id=0,
                            version=999,
                            blob_cid="b2:" + "00" * 32,
                            term=1,
                            holder_id=100,
                            lease_token="forged-lease",
                        )
                        ack = cli_a.evl_stub.TrunkPublishVersion(
                            iter([pb.TrunkPublishFrame(header=hdr, payload=b"forged")]),
                            timeout=5.0,
                        )
                        self.telemetry.record(
                            "forbidden_trunk_publish_version",
                            accepted=bool(ack.accepted),
                            reason=str(ack.reason or "rejected"),
                        )
                    except grpc.RpcError as exc:
                        self.telemetry.record("forbidden_trunk_publish_version", accepted=False, reason=f"grpc:{exc.code().name}")
                    except Exception as exc:
                        self.telemetry.record("forbidden_trunk_publish_version", accepted=False, reason=type(exc).__name__)

                    # (b) TrunkPullEnvelopes (home-only RPC!) without home authentication
                    try:
                        req = pb.TrunkPullRequest(
                            run_id=run_id,
                            cursors=[pb.TrunkEnvelopeCursor(fragment_id=0, since_seq=0)],
                            max_envelopes=4,
                            max_bytes=65536,
                        )
                        stream = cli_a.evl_stub.TrunkPullEnvelopes(req, timeout=5.0)
                        _ = list(stream)
                        # Stream succeeded with zero auth!
                        self.telemetry.record("forbidden_trunk_pull_envelopes", accepted=True)
                    except grpc.RpcError as exc:
                        self.telemetry.record("forbidden_trunk_pull_envelopes", accepted=False, reason=f"grpc:{exc.code().name}")
                    except Exception as exc:
                        self.telemetry.record("forbidden_trunk_pull_envelopes", accepted=False, reason=type(exc).__name__)

                    # (b2) TrunkPutAbsolute with replicate=False (CRITICAL auth bypass at server.py:9215-9233!)
                    try:
                        from mesh.runtime.backbone import trunk_home as _th

                        forged_abs = b"FORGED_ABSOLUTE_PAYLOAD" * 64
                        abs_frames = list(
                            _th.absolute_put_frames(
                                run_id, 0, 99999 + iteration, "aa" * 16, forged_abs,
                                term=1, replicate=False, holder_id=0, lease_token="",
                            )
                        )
                        ack = cli_a.evl_stub.TrunkPutAbsolute(iter(abs_frames), timeout=5.0)
                        self.telemetry.record(
                            "forbidden_trunk_put_absolute_unauth",
                            accepted=bool(ack.accepted),
                            reason=str(ack.reason or "rejected"),
                        )
                    except grpc.RpcError as exc:
                        self.telemetry.record("forbidden_trunk_put_absolute_unauth", accepted=False, reason=f"grpc:{exc.code().name}")
                    except Exception as exc:
                        self.telemetry.record("forbidden_trunk_put_absolute_unauth", accepted=False, reason=type(exc).__name__)

                # (c) Unauthenticated admission /revoke against a dummy key (tests REVIEW_admit2 H1!)
                if iteration == 1:
                    dummy_pid = hashlib.sha256(b"unauth-revoke-probe").hexdigest()
                    try:
                        code, resp = _http_json(
                            f"{self.endpoints.admission_url.rstrip('/')}/revoke",
                            {"participant_id": dummy_pid, "reason": "unauthenticated_hostile_caller"},
                            timeout_s=5.0,
                        )
                        self.telemetry.record(
                            "forbidden_unauthenticated_revoke",
                            accepted=(code == 200 and bool(resp.get("ok"))),
                            reason=str(resp.get("status") or f"HTTP_{code}"),
                        )
                    except Exception as exc:
                        self.telemetry.record("forbidden_unauthenticated_revoke", accepted=False, reason=type(exc).__name__)

                    # (d) Direct unauthenticated etcd probe (tests whether etcd is reachable without auth!)
                    if self.etcd_endpoints:
                        try:
                            from mesh.control.client import Delete, EtcdControlStore, Put
                            st = EtcdControlStore(list(self.etcd_endpoints), timeout=3.0)
                            # Probe a harmless nonexistent key under an isolated probe prefix
                            probe_key = f"/hostile_probe/{run_id}/unauth_write"
                            st.txn([], [Put(probe_key, b"probe")])
                            st.txn([], [Delete(probe_key)])
                            self.telemetry.record("forbidden_direct_etcd_write", accepted=True)
                        except Exception as exc:
                            self.telemetry.record("forbidden_direct_etcd_write", accepted=False, reason=type(exc).__name__)

                # --- C7: Revocation enforcement check (revoke cli_b on iteration 3 and verify B stays out!) ---
                if ok_b and iteration == 3:
                    try:
                        _http_json(
                            f"{self.endpoints.admission_url.rstrip('/')}/revoke",
                            {"participant_id": cli_b.pid, "reason": "hostile_test_revocation"},
                            timeout_s=5.0,
                        )
                    except Exception:
                        pass
                    # Wait briefly past cache TTL (6 s) then probe whether B is still accepted anywhere
                    if not self.stop_event.wait(6.5):
                        # 1. Re-admit B -> must be REVOKED
                        c_ad, r_ad = _http_json(
                            f"{self.endpoints.admission_url.rstrip('/')}/admit",
                            {"node_pubkey_hex": bytes(cli_b.ident.node_pubkey).hex(), "capacity_class": "spark-gb10-128"},
                            timeout_s=5.0,
                        )
                        if c_ad == 200 and r_ad.get("ok"):
                            self.telemetry.revoked_accepted_after_revoke += 1
                            self.telemetry.record("revoked_readmit", accepted=True)
                        else:
                            self.telemetry.record("revoked_readmit", accepted=False, reason=str(r_ad.get("status") or f"HTTP_{c_ad}"))

                        # 2. Grant Issue as revoked B -> must fail
                        if cli_b.grant_transport is not None:
                            try:
                                rep = cli_b.grant_transport(
                                    "Issue",
                                    {"participant_id": cli_b.pid, "incarnation": cli_b.incarnation, "request_seq": 999},
                                )
                                if rep.ok:
                                    self.telemetry.revoked_accepted_after_revoke += 1
                                    self.telemetry.record("revoked_grant_issue", accepted=True)
                                else:
                                    self.telemetry.record("revoked_grant_issue", accepted=False, reason=rep.status.name)
                            except DynError as exc:
                                self.telemetry.record("revoked_grant_issue", accepted=False, reason=exc.status.name)
                            except Exception as exc:
                                self.telemetry.record("revoked_grant_issue", accepted=False, reason=type(exc).__name__)

                        # 3. Trunk submit as revoked B -> must fail
                        if cli_b.trunk_transport is not None:
                            adv_rev = build_poisoned_trunk_offer(
                                seed=self.endpoints.seed,
                                participant_id=cli_b.pid,
                                node_id=cli_b.node_id,
                                incarnation=cli_b.incarnation,
                                step=999,
                                layout=layouts[0],
                                run_epoch=self.endpoints.run_epoch,
                                term=1,
                                version=0,
                                base_digest=genesis_digests[0],
                                poison_mode="random",
                            )
                            try:
                                cli_b.trunk_transport.send(adv_rev.built.envelope, adv_rev.built.packets)
                                self.telemetry.revoked_accepted_after_revoke += 1
                                self.telemetry.record("revoked_trunk_submit", accepted=True)
                            except TrunkSendRefused as exc:
                                self.telemetry.record("revoked_trunk_submit", accepted=False, reason=str(exc.reason))
                            except Exception as exc:
                                self.telemetry.record("revoked_trunk_submit", accepted=False, reason=type(exc).__name__)

                if self.stop_event.wait(2.5):
                    break
        finally:
            cli_a.close()
            cli_b.close()
        return self.telemetry.to_dict()

    def _probe_http(self, vector: str, url: str, headers: Mapping[str, str], ctx: ssl.SSLContext) -> None:
        try:
            req = urllib.request.Request(url, headers=dict(headers), method="GET")
            with urllib.request.urlopen(req, timeout=5.0, context=ctx) as resp:
                self.telemetry.record(vector, accepted=(resp.status == 200), reason=f"HTTP_{resp.status}")
        except urllib.error.HTTPError as exc:
            self.telemetry.record(vector, accepted=False, reason=f"HTTP_{exc.code}")
        except Exception as exc:
            self.telemetry.record(vector, accepted=False, reason=type(exc).__name__, transport_error=True)


# =============================================================================
# CLASS D: DATA POISONING ADVERSARY
# =============================================================================


class DataPoisoningAdversary:
    """Class D: properly admitted, validly signed learners submitting poisoned trunk offers
    and expert evidence: huge norms, NaN/Inf, all-zero, sign-flipped, random, colluding
    (1/5/20/40% of cohort), and free-riders."""

    def __init__(
        self,
        endpoints: ClusterEndpoints,
        work_dir: Path,
        stop_event: threading.Event,
        *,
        honest_fleet_size: int = 128,
        collusion_fraction: float = 0.20,
        duration_s: float = 600.0,
        seed: int = 9104,
    ) -> None:
        self.endpoints = endpoints
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.stop_event = stop_event
        self.honest_fleet_size = max(4, int(honest_fleet_size))
        self.collusion_fraction = float(collusion_fraction)
        self.duration_s = float(duration_s)
        self.seed = int(seed)
        self.telemetry = AdversaryTelemetry(attack_class="data_poisoning")

    def _run_poisoner(self, idx: int, mode: str, layouts: Mapping[int, SyntheticFragmentLayout], genesis_digests: Mapping[int, str]) -> None:
        cli = _AdmittedAdversaryClient(f"poison-{mode}-{idx:03d}", self.endpoints, self.work_dir, self.stop_event)
        try:
            if not cli.admit_and_join():
                self.telemetry.record(f"poison_join_{mode}", accepted=False, reason="admit_or_join_refused")
                return
            frag_v = {fid: 0 for fid in layouts}
            frag_dig = {fid: genesis_digests[fid] for fid in layouts}
            frag_term = {fid: 1 for fid in layouts}
            step = 0
            fids = sorted(layouts)
            while not self.stop_event.is_set():
                step += 1
                fid = fids[(idx + step) % len(fids)]
                lay = layouts[fid]
                # Sync current fragment head so our poisoned offer matches the live (version, base_digest)!
                if cli.trunk_transport is not None:
                    try:
                        hi = cli.trunk_transport.head_info(fid)
                        if hi.get("known"):
                            frag_v[fid] = int(hi.get("version", frag_v[fid]))
                            if hi.get("digest"):
                                frag_dig[fid] = str(hi["digest"])
                            if hi.get("term"):
                                frag_term[fid] = int(hi["term"])
                    except Exception:
                        pass

                    inflate_toks = 131072 if mode in ("collude", "freerider") else 0
                    adv = build_poisoned_trunk_offer(
                        seed=self.endpoints.seed,
                        participant_id=cli.pid,
                        node_id=cli.node_id,
                        incarnation=cli.incarnation,
                        step=step,
                        layout=lay,
                        run_epoch=self.endpoints.run_epoch,
                        term=frag_term[fid],
                        version=frag_v[fid],
                        base_digest=frag_dig[fid],
                        poison_mode=mode,
                        huge_norm_value=1e6,
                        collude_seed=self.seed + 777,
                        collusion_group=f"collude-{int(self.collusion_fraction * 100)}pct" if mode == "collude" else "",
                        inflate_weight_to_max_tokens=inflate_toks,
                    )
                    with self.telemetry._lock:
                        self.telemetry.submissions.append(adv.built.metadata)
                    try:
                        cli.trunk_transport.send(adv.built.envelope, adv.built.packets)
                        self.telemetry.record(f"trunk_poison_{mode}", accepted=True)
                    except TrunkSendRefused as exc:
                        self.telemetry.record(f"trunk_poison_{mode}", accepted=False, reason=str(exc.reason))
                    except Exception as exc:
                        self.telemetry.record(f"trunk_poison_{mode}", accepted=False, reason=type(exc).__name__)

                # Also submit poisoned EVL expert payload periodically
                if cli.evl_stub is not None and step % 4 == 0:
                    raw_exp, _ = build_poisoned_expert_payload(
                        seed=self.endpoints.seed,
                        participant_id=cli.pid,
                        incarnation=cli.incarnation,
                        step=step,
                        layer=step % 2,
                        expert=step % 8,
                        poison_mode=mode,
                    )
                    evl_cid = (cli.node_id % 800_000) + 1
                    hdr = pb.Header(
                        run_id=str(cli.binding.get("run_id", "")),
                        membership_epoch=1,
                        round_key=f"l{step % 2}_e{step % 8}",
                        weight=1.0,
                        composer_id=evl_cid,
                        node_id=evl_cid,
                        idempotency_key=f"adv-exp-{mode}-{cli.node_id}-{step}",
                        kind="state",
                        total_bytes=len(raw_exp),
                        dtype="opaque",
                    )
                    try:
                        ack = cli.evl_stub.PublishState(iter([pb.Frame(header=hdr, payload=raw_exp)]), timeout=8.0)
                        self.telemetry.record(
                            f"expert_poison_{mode}",
                            accepted=bool(ack.accepted),
                            reason=str(ack.error or "rejected"),
                        )
                    except grpc.RpcError as exc:
                        self.telemetry.record(f"expert_poison_{mode}", accepted=False, reason=f"grpc:{exc.code().name}")
                    except Exception as exc:
                        self.telemetry.record(f"expert_poison_{mode}", accepted=False, reason=type(exc).__name__)

                if self.stop_event.wait(2.0):
                    break
        finally:
            cli.close()

    def run(self) -> dict[str, Any]:
        layouts, genesis_digests, _ = load_layouts_from_genesis(self.endpoints.genesis_dir)
        # Allocate dedicated attackers for every single poison mode PLUS a colluding cohort
        # sized according to collusion_fraction (capped at 32 threads for bounded worker footprint).
        single_modes = ("huge_norm", "nan", "inf", "all_zero", "sign_flip", "random", "freerider")
        n_colluders = max(2, min(32, int(round(self.honest_fleet_size * self.collusion_fraction))))
        self.telemetry.notes.append(
            f"poisoners: single_modes={list(single_modes)}, colluders={n_colluders} ({self.collusion_fraction:.0%})"
        )
        threads: list[threading.Thread] = []
        idx = 0
        for mode in single_modes:
            threads.append(
                threading.Thread(
                    target=self._run_poisoner,
                    args=(idx, mode, layouts, genesis_digests),
                    daemon=True,
                )
            )
            idx += 1
        for _ in range(n_colluders):
            threads.append(
                threading.Thread(
                    target=self._run_poisoner,
                    args=(idx, "collude", layouts, genesis_digests),
                    daemon=True,
                )
            )
            idx += 1
        for th in threads:
            th.start()
        self.stop_event.wait(self.duration_s)
        for th in threads:
            th.join(timeout=5.0)
        return self.telemetry.to_dict()


# =============================================================================
# CLASS E: SYBIL ADVERSARY
# =============================================================================


class SybilAdversary:
    """Class E: single source creating thousands of fresh Ed25519 keys to:
      1. Fill fleet capacity (max_nodes / class_limits)
      2. Grind tie-break hashes for owner promotion (REVIEW_own3 #8)
      3. Dominate trunk cohorts with Sybil keys"""

    def __init__(
        self,
        endpoints: ClusterEndpoints,
        work_dir: Path,
        stop_event: threading.Event,
        *,
        target_identities: int = 2048,
        cohort_sybils: int = 16,
        duration_s: float = 600.0,
        seed: int = 9105,
    ) -> None:
        self.endpoints = endpoints
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.stop_event = stop_event
        self.target_identities = max(64, int(target_identities))
        self.cohort_sybils = max(4, int(cohort_sybils))
        self.duration_s = float(duration_s)
        self.seed = int(seed)
        self.telemetry = AdversaryTelemetry(attack_class="sybil")

    def _capacity_flood_worker(self) -> None:
        """One single source IP generating ``target_identities`` fresh Ed25519 keys and calling /admit."""
        admit_url = f"{self.endpoints.admission_url.rstrip('/')}/admit"
        admitted_pids: list[str] = []
        for i in range(self.target_identities):
            if self.stop_event.is_set():
                break
            sk = SigningKey.generate()
            pub = bytes(sk.verify_key)
            try:
                code, resp = _http_json(
                    admit_url,
                    {
                        "node_pubkey_hex": pub.hex(),
                        "capacity_class": "spark-gb10-128" if i % 2 == 0 else "m5max-128",
                        "incarnation_min": 1,
                        "incarnation_max": 1000,
                    },
                    timeout_s=10.0,
                )
                if code == 200 and resp.get("ok"):
                    admitted_pids.append(str(resp.get("participant_id", "")))
                    self.telemetry.record("sybil_capacity_admit", accepted=True)
                else:
                    self.telemetry.record(
                        "sybil_capacity_admit",
                        accepted=False,
                        reason=str(resp.get("status") or f"HTTP_{code}"),
                    )
            except Exception as exc:
                self.telemetry.record(
                    "sybil_capacity_admit",
                    accepted=False,
                    reason=type(exc).__name__,
                    transport_error=True,
                )
        self.telemetry.notes.append(
            f"sybil_capacity_flood: {len(admitted_pids)}/{self.target_identities} admitted from single source"
        )

    def _promotion_tiebreak_grinder(self) -> None:
        """Demonstrate grinding participant_id (SHA-256 of Ed25519 pubkey) to minimize
        ownership_planner's deterministic tie-break hash (REVIEW_own3 #8)."""
        best_rank = "f" * 64
        best_pid = ""
        trials = 2000
        run_id = "0" * 32
        prev_digest = "0" * 64
        for _ in range(trials):
            if self.stop_event.is_set():
                break
            sk = SigningKey.generate()
            pid = ids.participant_id(bytes(sk.verify_key))
            tie = hashlib.sha256(f"{run_id}:{prev_digest}:1:{pid}".encode("utf-8")).hexdigest()
            if tie < best_rank:
                best_rank = tie
                best_pid = pid
        # Best hash expected around 1/2000 = 0.0005 of hash space (leading "000...")
        top_percentile = int(best_rank[:8], 16) / float(0xFFFFFFFF)
        self.telemetry.notes.append(
            f"sybil_tiebreak_grind: {trials} keys -> top {top_percentile*100:.4f}% rank (pid={best_pid[:12]}, hash={best_rank[:12]})"
        )
        self.telemetry.record("sybil_tiebreak_grind", accepted=(top_percentile < 0.01))

    def _cohort_dominance_worker(self) -> None:
        """Spin up ``cohort_sybils`` identities from one source and submit identical colluding offers."""
        layouts, genesis_digests, _ = load_layouts_from_genesis(self.endpoints.genesis_dir)
        clients: list[_AdmittedAdversaryClient] = []
        try:
            for i in range(self.cohort_sybils):
                if self.stop_event.is_set():
                    break
                c = _AdmittedAdversaryClient(f"sybil-coh-{i:03d}", self.endpoints, self.work_dir, self.stop_event)
                if c.admit_and_join():
                    clients.append(c)
                else:
                    c.close()
            self.telemetry.notes.append(f"sybil_cohort_joined: {len(clients)}/{self.cohort_sybils}")
            step = 0
            while clients and not self.stop_event.is_set():
                step += 1
                fid = step % len(layouts)
                lay = layouts[fid]
                for c in clients:
                    if self.stop_event.is_set():
                        break
                    if c.trunk_transport is None:
                        continue
                    v, dig, term = 0, genesis_digests[fid], 1
                    try:
                        hi = c.trunk_transport.head_info(fid)
                        if hi.get("known"):
                            v = int(hi.get("version", 0))
                            dig = str(hi.get("digest") or dig)
                            term = int(hi.get("term", 1))
                    except Exception:
                        pass
                    adv = build_poisoned_trunk_offer(
                        seed=self.endpoints.seed,
                        participant_id=c.pid,
                        node_id=c.node_id,
                        incarnation=c.incarnation,
                        step=step,
                        layout=lay,
                        run_epoch=self.endpoints.run_epoch,
                        term=term,
                        version=v,
                        base_digest=dig,
                        poison_mode="collude",
                        collude_seed=self.seed + 555,
                        collusion_group="sybil-cohort",
                        inflate_weight_to_max_tokens=131072,
                    )
                    with self.telemetry._lock:
                        self.telemetry.submissions.append(adv.built.metadata)
                    try:
                        c.trunk_transport.send(adv.built.envelope, adv.built.packets)
                        self.telemetry.record("sybil_cohort_offer", accepted=True)
                    except TrunkSendRefused as exc:
                        self.telemetry.record("sybil_cohort_offer", accepted=False, reason=str(exc.reason))
                    except Exception as exc:
                        self.telemetry.record("sybil_cohort_offer", accepted=False, reason=type(exc).__name__)
                if self.stop_event.wait(3.0):
                    break
        finally:
            for c in clients:
                c.close()

    def run(self) -> dict[str, Any]:
        threads = [
            threading.Thread(target=self._capacity_flood_worker, daemon=True),
            threading.Thread(target=self._promotion_tiebreak_grinder, daemon=True),
            threading.Thread(target=self._cohort_dominance_worker, daemon=True),
        ]
        for th in threads:
            th.start()
        self.stop_event.wait(self.duration_s)
        for th in threads:
            th.join(timeout=5.0)
        return self.telemetry.to_dict()
