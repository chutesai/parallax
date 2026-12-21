"""Real-wire synthetic learner and multi-learner packed worker pool.

Every synthetic learner runs the REAL participant wire protocols with its own
freshly generated Ed25519 identity (NEVER pre-sealed):
  1. Dynamic admission: POST ``/admit`` to ValidatorAdmissionAuthority ->
     validator-quorum-signed ``AdmissionRecord`` + ``control-service``-signed
     ``join.token``.
  2. Trust anchor & head verification: REAL ``HeadKeeper`` + ``DiscoveryClient``
     against the ``pxp2p`` sidecar (root-pinned trust, signature + CRL checks).
  3. Join & session: REAL ``DynJoin.Join`` (``build_join_request``, ``run_join``,
     ``verify_join_reply``) through ``RelayPool`` -> ``JoinCertificate`` +
     ``incarnation`` + etcd session lease.
  4. Heartbeats & liveness: REAL ``DynHeartbeatSink`` sending signed heartbeats
     with advancing progress so ``Members`` sets ``training_entitled=True`` and
     renews the authorization lease.
  5. Grants & corpus blocks: REAL ``DynGrants.Issue`` & ``DynGrants.Complete``
     over ``RelayPool``, plus REAL HTTPS+Ed25519 ``GET /blocks/...`` against
     ``CanonAsyncServer`` (signed with ``sign_block_http_request``).
  6. Trunk sync: REAL ``RelayLearnerTransport`` + ``LearnerTrunkAuth`` sending
     deterministic CSRC/hq4 + ``RAVG1\\0`` offers via ``TrunkSubmitEnvelope``,
     polling ``TrunkFetchVersion``, verifying home Ed25519 signatures, verifying
     blob CIDs/frames, and journaling to ``trunk_install_journal.jsonl``.
  7. Expert folds: REAL EVL ``PublishState`` + ``SyncExperts`` with deterministic
     ``MEXP1\\0`` payloads.

No torch and no GPU are used by learners. Payloads are generated deterministically
on demand and discarded immediately after RPC completion so 1,000+ learners fit
easily in bounded memory across packed multi-threaded worker processes.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import random
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import grpc

from mesh.control import schema as S
from mesh.data.canon_trust import sign_block_http_request
from mesh.discovery.client import DiscoveryClient
from mesh.identity.keys import NodeIdentity
from mesh.participant import boot as PBoot
from mesh.participant import session as SS
from mesh.participant.backends.synthetic.layout import (
    SyntheticFragmentLayout,
    load_layouts_from_genesis,
)
from mesh.participant.backends.synthetic.payloads import (
    build_expert_fold_payload,
    build_trunk_offer,
    verify_expert_fold_payload,
)
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import backbone_pb2_grpc as pb_grpc
from mesh.runtime.backbone.trunk_auth import LearnerTrunkAuth, node_id_for_pubkey
from mesh.runtime.backbone.trunk_transport import (
    RelayLearnerTransport,
    TrunkSendRefused,
    TrunkTransportError,
)
from mesh.runtime.trunk_syncer import coverage as _COV
from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, cid_of
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

logger = logging.getLogger("synthetic_learner")


COVERAGE_MAX_OFFERS_PER_STEP = 2      # the real learner's send lane takes two uploads at once
COVERAGE_RECHECK_AFTER_S = 2.0        # after a send this slow, re-read the heads before the next offer
# Sealed ``install_on_turn`` (TRUNK_DOWNLINK.md): a learner follows every fragment's records
# without their blobs and brings a fragment's base up to date only for a round it is scheduled
# in. Up to this many versions behind it fetches the chain of published blobs; further behind,
# the newest absolute at or below the target and the blobs after it.
INSTALL_CHAIN_MAX = 4


def sweep_due_fragments(step: int, frag_ids: Sequence[int], H: int) -> list[int]:
    """The step-clocked sweep (schedule off): fragment index ``idx`` is due on
    every step with ``(step + idx) % H == 0``, i.e. one fragment per step
    from the highest index down, the same order for every learner."""
    return [fid for idx, fid in enumerate(frag_ids) if (int(step) + idx) % int(H) == 0]


SLOW_STEPS_KEPT = 24      # per learner (measurement only)


@dataclass
class LearnerBehavior:
    """Per-learner behavioral profile and fault/churn knobs."""

    label: str
    capacity_class: str = "spark-gb10-128"  # "spark-gb10-128" | "m5max-128"
    profile: str = "spark"                  # "spark" | "m5" | "straggler"
    step_time_s: float = 0.25
    step_jitter_s: float = 0.05
    join_delay_s: float = 0.0
    leave_after_s: float = 0.0              # 0 = stay for full duration
    crash_without_goodbye: bool = False
    rejoin_after_s: float = 0.0             # >0 = rejoin with incarnation+1 after leave/crash
    network_delay_s: float = 0.0
    packet_loss_prob: float = 0.0
    stall_prob: float = 0.0
    stall_duration_s: float = 2.0
    fault_mode: str = "none"                # "none" | "malformed_offer" | "stale_offer" | "wrong_digest" | "bad_auth"
    fault_every_n_offers: int = 0           # 0 = if fault_mode != none, every offer; else every Kth offer
    density: float = 0.125
    debt_density_ratio: float = 0.0
    steps_per_round: int = 24               # H
    tokens_per_step: int = 4096
    enable_grants: bool = True
    enable_corpus: bool = True
    enable_experts: bool = True
    expert_fold_every_steps: int = 12
    expert_kit_evidence: bool = False       # expert lane hook: kit-format evidence to owner slots (mesh/sim/kit_expert_learner.py)
    crash_mid_grant: bool = False
    router_skew_alpha: float = 1.1
    expert_payload_bytes: int = 1024
    expert_layers: int = 2
    expert_count: int = 8
    source_ip: str = ""                     # optional local loopback bind IP (e.g. 127.0.1.x) for per-IP rate-limit testing
    grant_every_steps: int = 0              # 0 = default cadence; N = take one grant every N steps (one grant per trunk window)
    offer_fragments: int = 0                # 0 = offer on every fragment; N = only on the first N fragment ids
    swarm_fault: str = "none"               # sealed trunk_swarm only: "none" | "garbage" | "stall" (a hostile swarm peer)
    # sealed dist_mirrors.volunteers only. dist_serve: this learner OPTS IN to serve the blobs it holds (a serve
    # process of its own beside it). dist_serve_fault: "none" | "garbage" | "stall" (the hostile volunteer of the
    # synthetic backend, honest for dist_serve_fault_after_s) | "liar" (claims much, serves little)
    dist_serve: bool = False
    dist_serve_fault: str = "none"
    dist_serve_fault_after_s: float = 90.0
    dist_trusted_only: bool = False         # this learner's own choice: never dial a volunteer
    # a learner that keeps downloading and installs nothing from it (seen on real hardware): after each
    # poll of a fragment it reads everything the relay holds of that fragment again, this many times
    greedy_reads: int = 0
    # sealed attestation only. attestation_dir: where this learner finds its attestation config
    # ("<label>.json", else "default.json": what a package's installer would have written into its volume;
    # none found = it asks for admission as class none). attestation_fault: "none" | "no_renewal" (attests
    # at admission, then never renews) | "forged_renewal" (renews with evidence made for something else)
    #   "relayed_quote" (its admission evidence was made for ANOTHER session: a quote taken from another
    #   machine) | "replayed_renewal" (sends one valid renewal, then the same envelope again and again)
    attestation_dir: str = ""
    attestation_fault: str = "none"
    # sealed learner_protection only. bundle_root: the release bundle this learner is installed from (what
    # its package holds); the protected start verifies it and loads its protection library.
    # protection_fault: "none" | "forged_commitment" (no library: a commitment made by hand that claims the
    # release's protection class, sent as the envelope's runtime component)
    bundle_root: str = ""
    protection_fault: str = "none"
    receipt_log_dir: str = ""               # a proof driver's directory for the transport's receipt log ("" = no log)


def learner_relays(peers, endpoint_of, allowed_endpoints) -> list:
    """Dedicated control relay placement: the peers whose endpoint has the port of one of the relays a learner
    is given (the control relays are not among them). The order is kept; with nothing left, the peers as given."""
    ports = {str(ep).rsplit(":", 1)[-1] for ep in allowed_endpoints}

    def _allowed(peer) -> bool:
        try:
            return str(endpoint_of(bytes(peer))).rsplit(":", 1)[-1] in ports
        except Exception:
            return False

    kept = [p for p in peers if _allowed(p)]
    return kept or list(peers)


def bench_relay_first(peers, endpoint_of, bench_endpoint: str) -> list:
    """Single-relay load bench: the relay whose endpoint has the bench endpoint's port comes first."""
    port = str(bench_endpoint).rsplit(":", 1)[-1]

    def _is_bench(peer) -> bool:
        try:
            return str(endpoint_of(bytes(peer))).rsplit(":", 1)[-1] == port
        except Exception:
            return False

    return sorted(peers, key=lambda p: 0 if _is_bench(p) else 1)


class _MidGrantCrash(Exception):
    """Internal signal raised when a learner crashes abruptly while holding an active grant."""


@dataclass
class ClusterEndpoints:
    """Shared read-only cluster configuration handed to learner workers."""

    trust_dir: Path
    sidecar_ctl: str                        # "127.0.0.1:<port>" (local pxp2p API)
    admission_url: str                      # "https://127.0.0.1:<port>"
    genesis_dir: Path
    trunk_relays: tuple[str, ...]           # ("127.0.0.1:9500", ...)
    home_pubkeys: dict[str, bytes]          # holder_id -> 32B pubkey
    canon_urls: tuple[str, ...] = ()        # ("https://127.0.0.1:<port>", ...)
    canon_ca_certs: tuple[Path, ...] = ()
    admission_tls_sha256: bytes = b""       # Pinned TLS SHA-256 of admission gateway
    canon_signed_manifest_path: Path | None = None
    owner_composers: tuple[int, ...] = ()   # Real dynamic expert owner composer IDs
    package_digest: bytes = b"\x00" * 32
    run_epoch: int = 0
    seed: int = 1337
    shared_trust_anchors: Any = None        # Optional pre-verified TrustAnchors cache
    shared_layouts: dict[int, SyntheticFragmentLayout] | None = None
    shared_genesis_digests: dict[int, str] | None = None
    shared_canon_manifest: dict[str, Any] | None = None
    shared_worker_t0: float = 0.0
    open_admission_reader: Any = None       # Optional control-store OpenAdmissionStoreReader
    swarm_seeds: tuple[str, ...] = ()       # sealed trunk_swarm: "host:port" of the seed beside each relay
    dist_bootstrap: tuple[str, ...] = ()    # sealed dist_mirrors: addresses to read the signed mirror list from
    dist_registrar: str = ""                # sealed volunteers: where a learner that serves announces itself
    dist_serve_pid_dir: str = ""            # proof drivers: where serve processes write their pids
    bench_relay: str = ""                   # single-relay load bench only: the relay every learner's session prefers
    learner_relays_only: bool = False       # dedicated control relay placement: sessions use trunk_relays only


@dataclass
class LearnerTelemetry:
    label: str
    participant_id: str = ""
    node_id: int = 0
    incarnation: int = 0
    capacity_class: str = ""
    profile: str = ""
    joined: bool = False
    currently_live: bool = False
    left: bool = False
    crashed: bool = False
    rejoins: int = 0
    session_lapses: int = 0
    steps: int = 0
    offers_sent: int = 0
    offers_accepted_rpc: int = 0
    offers_refused: int = 0
    fault_offers_sent: int = 0
    fault_offers_refused: int = 0
    installs: int = 0
    bytes_sent: int = 0
    bytes_received: int = 0
    # install_on_turn accounting (all zero when the key is not sealed)
    plan_records: int = 0             # records followed without their blob
    plan_record_bytes: int = 0        # their canonical size (what following the plan costs on the downlink)
    installs_chain: int = 0           # turn installs served by a chain of published blobs
    installs_absolute: int = 0        # turn installs served by an absolute (plus the blobs after it)
    installs_ahead: int = 0           # of those, started one round before the turn
    install_failed: int = 0           # the relay no longer held what the install needed
    install_bytes_chain: int = 0
    install_bytes_absolute: int = 0
    # sealed sync_compact: turn installs served by ONE delta a mirror composed from the chain
    installs_composed: int = 0
    install_bytes_composed: int = 0
    install_composed_versions: int = 0
    install_composed_unavailable: int = 0
    install_seconds: float = 0.0
    install_gaps: list[int] = field(default_factory=list)   # versions skipped per turn install
    # how long a published blob took to arrive once its record was known (every mode; a sample)
    blob_fetches: int = 0
    blob_fetch_s: list[float] = field(default_factory=list)
    # sealed trunk_swarm accounting (all zero when the key is not sealed); bytes are model bytes
    # sealed publication_zstd_level: containers this learner unwrapped (bounded by the fragment) and
    # whose content it checked against the content id in the signed record (all zero without the key)
    offer_bytes_on_wire: int = 0      # sealed offer_coding: what the uploads weighed (bytes_sent counts frames as built)
    greedy_read_bytes: int = 0        # behaviour greedy_reads: model bytes downloaded and thrown away
    greedy_reads_refused: int = 0     # of those reads, refused by the relay (sealed relay_egress_budget with refuse)
    z_blobs_verified: int = 0
    z_blobs_refused: int = 0
    z_bytes_wire: int = 0
    z_bytes_inner: int = 0
    z_unwrap_seconds: float = 0.0
    swarm_fetches: int = 0
    swarm_fetch_failed: int = 0           # the swarm gave nothing: the relay RPC was used
    swarm_deadline_fetches: int = 0       # fetches that ran into the peer deadline
    swarm_bytes_peer: int = 0             # from other learners
    swarm_bytes_seed: int = 0             # from a seed, inside its budget
    swarm_bytes_seed_forced: int = 0      # from a seed after the deadline
    swarm_bytes_relay: int = 0            # from the relay RPC (fallback)
    swarm_bytes_wasted: int = 0           # garbage or duplicate chunks
    swarm_bytes_served: int = 0           # uploaded to other learners
    swarm_banned_garbage: int = 0
    # this learner's node counters at the end (ban_policy 2): requests that got no answer in time, how
    # many of them counted as a strike, how many did not and why, bans a later delivery lifted
    swarm_node_counters: dict = field(default_factory=dict)
    swarm_node_stats: dict = field(default_factory=dict)   # the node's own timing of its requests (measurement only)
    swarm_ban_events: list = field(default_factory=list)   # [peer node id, why] for every ban this node issued
    swarm_banned_stall: int = 0
    # sealed dist_mirrors accounting (all zero when the key is not sealed); bytes are model bytes
    dist_fetches: int = 0
    dist_fetch_failed: int = 0            # the mirrors gave nothing: the relay RPC was used
    dist_bytes_mirror: int = 0            # verified blobs from mirrors
    dist_bytes_relay: int = 0             # from the relay RPC (fallback)
    dist_bytes_wasted: int = 0            # received from a mirror and dropped (garbage, broken transfers)
    dist_stats: dict = field(default_factory=dict)   # the fetcher's own counters, per mirror, and what it avoided
    dist_serve_url: str = ""              # sealed volunteers: the address this learner's serve process announced
    dist_serve_status: dict = field(default_factory=dict)   # that process's own counters at the end
    grants_issued: int = 0
    grants_completed: int = 0
    grant_parts_completed: int = 0
    corpus_blocks_fetched: int = 0
    corpus_blocks_verified: int = 0
    corpus_bytes_fetched: int = 0
    expert_folds_published: int = 0
    expert_folds_installed: int = 0
    expert_folds_verified: int = 0
    expert_evidence_sent: int = 0
    mid_grant_crashes: int = 0
    heartbeats_sent: int = 0
    join_latency_ms: float = 0.0
    # Where the FIRST join of this learner spent its time, milliseconds (measurement only): identity and
    # trust anchors, adopting the control head, the corpus manifest and sealed policy, the admission
    # request, the join call (with the relay pool), and everything after it up to the catch-up.
    first_join_phases_ms: dict[str, float] = field(default_factory=dict)
    grant_latencies_ms: list[float] = field(default_factory=list)
    submit_latencies_ms: list[float] = field(default_factory=list)
    install_lags: list[int] = field(default_factory=list)
    grant_completion_times_s: list[float] = field(default_factory=list)
    live_intervals_s: list[list[float]] = field(default_factory=list)
    grant_traces: list[dict[str, Any]] = field(default_factory=list)
    grant_retry: dict[str, Any] = field(default_factory=dict)   # only under the sealed grant retry rule
    # measurement only: steps whose work after the sleep took over 4 s, or whose sleep ended over 4 s late:
    # [seconds since the worker started, sleep late, heartbeat, grants, trunk offers, trunk polls and installs,
    # experts] (the first SLOW_STEPS_KEPT of a learner)
    slow_steps: list[list[float]] = field(default_factory=list)
    refusals_by_status: Counter = field(default_factory=Counter)
    errors: list[str] = field(default_factory=list)
    submissions: list[dict[str, Any]] = field(default_factory=list)
    signed_receipts: list[dict[str, Any]] = field(default_factory=list)
    install_journal: list[dict[str, Any]] = field(default_factory=list)
    expert_payloads: list[bytes] = field(default_factory=list)
    fragment_versions: dict[int, int] = field(default_factory=dict)
    trust: dict[str, Any] = field(default_factory=dict)     # sealed learner_protection / content keys only

    def _trust_now(self) -> dict[str, Any]:
        """Sealed learner_protection only: the protected start's status as it is NOW (claim bound, secret
        installed, armed, proofs made), not as it was when the learner started."""
        trust = dict(self.trust)
        if "protect" in trust:
            from mesh.participant.protect import start as _protect_start
            cur = _protect_start.current()
            if cur is not None:
                trust["protect"] = cur.status()
        return trust

    def summary_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            **({"trust": self._trust_now()} if self.trust else {}),
            "participant_id": self.participant_id,
            "node_id": self.node_id,
            "incarnation": self.incarnation,
            "capacity_class": self.capacity_class,
            "profile": self.profile,
            "joined": self.joined,
            "currently_live": self.currently_live,
            "left": self.left,
            "crashed": self.crashed,
            "rejoins": self.rejoins,
            "session_lapses": self.session_lapses,
            "steps": self.steps,
            "offers_sent": self.offers_sent,
            "offers_accepted_rpc": self.offers_accepted_rpc,
            "offers_refused": self.offers_refused,
            "fault_offers_sent": self.fault_offers_sent,
            "fault_offers_refused": self.fault_offers_refused,
            "installs": self.installs,
            "bytes_sent": self.bytes_sent,
            "bytes_received": self.bytes_received,
            "plan_records": self.plan_records,
            "plan_record_bytes": self.plan_record_bytes,
            "installs_chain": self.installs_chain,
            "installs_absolute": self.installs_absolute,
            "installs_ahead": self.installs_ahead,
            "install_failed": self.install_failed,
            "install_bytes_chain": self.install_bytes_chain,
            "install_bytes_absolute": self.install_bytes_absolute,
            "installs_composed": self.installs_composed,
            "install_bytes_composed": self.install_bytes_composed,
            "install_composed_versions": self.install_composed_versions,
            "install_composed_unavailable": self.install_composed_unavailable,
            "install_seconds": round(self.install_seconds, 3),
            "install_gaps": list(self.install_gaps[-512:]),
            "blob_fetches": self.blob_fetches,
            "blob_fetch_s": [round(x, 4) for x in self.blob_fetch_s[-512:]],
            "offer_bytes_on_wire": self.offer_bytes_on_wire,
            "greedy_read_bytes": self.greedy_read_bytes,
            "greedy_reads_refused": self.greedy_reads_refused,
            "z_blobs_verified": self.z_blobs_verified,
            "z_blobs_refused": self.z_blobs_refused,
            "z_bytes_wire": self.z_bytes_wire,
            "z_bytes_inner": self.z_bytes_inner,
            "z_unwrap_seconds": round(self.z_unwrap_seconds, 4),
            "swarm_fetches": self.swarm_fetches,
            "swarm_fetch_failed": self.swarm_fetch_failed,
            "swarm_deadline_fetches": self.swarm_deadline_fetches,
            "swarm_bytes_peer": self.swarm_bytes_peer,
            "swarm_bytes_seed": self.swarm_bytes_seed,
            "swarm_bytes_seed_forced": self.swarm_bytes_seed_forced,
            "swarm_bytes_relay": self.swarm_bytes_relay,
            "swarm_bytes_wasted": self.swarm_bytes_wasted,
            "swarm_bytes_served": self.swarm_bytes_served,
            "swarm_banned_garbage": self.swarm_banned_garbage,
            "swarm_banned_stall": self.swarm_banned_stall,
            "swarm_node_counters": dict(self.swarm_node_counters),
            "swarm_node_stats": dict(self.swarm_node_stats),
            "swarm_ban_events": list(self.swarm_ban_events),
            "dist_fetches": self.dist_fetches,
            "dist_fetch_failed": self.dist_fetch_failed,
            "dist_bytes_mirror": self.dist_bytes_mirror,
            "dist_bytes_relay": self.dist_bytes_relay,
            "dist_bytes_wasted": self.dist_bytes_wasted,
            "dist_stats": dict(self.dist_stats),
            "dist_serve_url": self.dist_serve_url,
            "dist_serve_status": dict(self.dist_serve_status),
            "grants_issued": self.grants_issued,
            "grants_completed": self.grants_completed,
            "grant_parts_completed": self.grant_parts_completed,
            "corpus_blocks_fetched": self.corpus_blocks_fetched,
            "corpus_blocks_verified": self.corpus_blocks_verified,
            "corpus_bytes_fetched": self.corpus_bytes_fetched,
            "expert_folds_published": self.expert_folds_published,
            "expert_folds_installed": self.expert_folds_installed,
            "expert_folds_verified": self.expert_folds_verified,
            "expert_evidence_sent": self.expert_evidence_sent,
            "mid_grant_crashes": self.mid_grant_crashes,
            "heartbeats_sent": self.heartbeats_sent,
            "join_latency_ms": round(self.join_latency_ms, 2),
            "first_join_phases_ms": {k: round(v, 1) for k, v in self.first_join_phases_ms.items()},
            "grant_completion_times_s": [round(t, 2) for t in self.grant_completion_times_s],
            "live_intervals_s": [[round(a, 2), round(b, 2)] for a, b in self.live_intervals_s],
            "refusals_by_status": dict(self.refusals_by_status),
            "error_count": len(self.errors),
            "errors": self.errors[:10],
            **({"grant_retry": dict(self.grant_retry)} if self.grant_retry else {}),
            **({"slow_steps": [list(x) for x in self.slow_steps]} if self.slow_steps else {}),
            **({"extra": dict(self.extra)} if getattr(self, "extra", None) else {}),
        }


def _http_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    timeout_s: float = 15.0,
    tls_sha256: bytes | None = None,
    source_ip: str = "",
) -> tuple[int, dict[str, Any]]:
    if url.startswith("https://"):
        if not tls_sha256:
            raise ssl.SSLError(f"refusing unpinned HTTPS request to {url}")
        from mesh.sim.validator_node import pinned_https_json

        return pinned_https_json(url, payload, tls_sha256=tls_sha256, method="POST", timeout_s=timeout_s)
    data = json.dumps(payload).encode("utf-8")
    if source_ip:
        import http.client
        from urllib.parse import urlparse

        parsed = urlparse(url)
        conn_cls = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        conn = conn_cls(
            parsed.hostname or "127.0.0.1",
            port,
            timeout=timeout_s,
            source_address=(str(source_ip), 0),
        )
        try:
            conn.request("POST", path, body=data, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw)
            except Exception:
                body = {"error": raw}
            return int(resp.status), body
        finally:
            conn.close()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"error": raw}
        return int(exc.code), body


def _fetch_anchors_with_retry(root: bytes, discovery: DiscoveryClient, stop_event: threading.Event, timeout_s: float = 45.0):
    deadline = time.monotonic() + timeout_s
    last_exc: Exception | None = None
    while time.monotonic() < deadline and not stop_event.is_set():
        try:
            return SS.TrustAnchors.from_discovery(root, discovery, now_ms=int(time.time_ns() // 1_000_000))
        except Exception as exc:
            last_exc = exc
            stop_event.wait(0.3)
    raise RuntimeError(f"timed out fetching trust anchors from pxp2p sidecar: {last_exc}")


class _Ahead:
    """One call on its own thread (sealed wide_area.join_fanout: connections opened while the join goes on).
    ``take()`` waits for it and returns what it built, or raises what it raised; ``drop(close)`` is for a
    join that failed before taking it."""

    def __init__(self, fn, name: str) -> None:
        self._out: list = []
        self._err: list = []
        self.taken = False

        def run() -> None:
            try:
                self._out.append(fn())
            except BaseException as exc:  # noqa: BLE001 - handed to the taker
                self._err.append(exc)

        self._thread = threading.Thread(target=run, name=name, daemon=True)
        self._thread.start()

    def wait(self) -> None:
        self._thread.join()

    def done(self) -> bool:
        return not self._thread.is_alive()

    def take(self):
        self._thread.join()
        self.taken = True
        if self._err:
            raise self._err[0]
        return self._out[0]

    def drop(self, close) -> None:
        if self.taken:
            return
        self._thread.join(timeout=30.0)
        self.taken = True
        if self._out:
            try:
                close(self._out[0])
            except Exception:  # noqa: BLE001
                pass


class SyntheticLearner:
    """One synthetic learner exercising every real wire protocol with bounded memory."""

    def __init__(
        self,
        behavior: LearnerBehavior,
        endpoints: ClusterEndpoints,
        *,
        volume_dir: Path,
        stop_event: threading.Event,
    ) -> None:
        self.behavior = behavior
        self.endpoints = endpoints
        self.volume = Path(volume_dir)
        self.volume.mkdir(parents=True, exist_ok=True)
        self.stop_event = stop_event
        self.telemetry = LearnerTelemetry(
            label=behavior.label,
            capacity_class=behavior.capacity_class,
            profile=behavior.profile,
        )
        self._rng = random.Random(
            int.from_bytes(
                hashlib.blake2b(f"{endpoints.seed}:{behavior.label}".encode(), digest_size=8).digest(),
                "little",
            )
        )
        if endpoints.shared_layouts is not None and endpoints.shared_genesis_digests is not None:
            self.layouts = endpoints.shared_layouts
            self.genesis_digests = endpoints.shared_genesis_digests
        else:
            self.layouts, self.genesis_digests, _ = load_layouts_from_genesis(endpoints.genesis_dir)

        self._frag_version: dict[int, int] = {fid: 0 for fid in self.layouts}
        self._frag_digest: dict[int, str] = {fid: self.genesis_digests[fid] for fid in self.layouts}
        self._frag_term: dict[int, int] = {fid: 1 for fid in self.layouts}
        # Sealed coverage schedule (TRUNK_COVERAGE.md): (strata, rotation start, salt) stamped
        # by the record of each fragment's current version (None = that record not seen; salt
        # None = the rotation's first record was not seen) and the last version offered on.
        self._frag_cov: dict[int, tuple[int, int, str | None] | None] = {
            fid: (1, 0, str(self.genesis_digests[fid])) for fid in self.layouts
        }
        self._frag_offered_v: dict[int, int] = {fid: -1 for fid in self.layouts}
        self._install_on_turn = False                                       # sealed; set in run()
        self._install_retry_at: dict[int, float] = {}                        # after a failed turn install
        self._swarm = None                                                  # sealed trunk_swarm: this learner's node
        self._dist = None                                                   # sealed dist_mirrors: this learner's fetcher
        self._frag_base_v: dict[int, int] = {fid: 0 for fid in self.layouts}  # version whose base bytes are held
        self._cov_cursor: int | None = None
        self._identity: NodeIdentity | None = None
        self._pool: SS.RelayPool | None = None
        self._keeper: SS.HeadKeeper | None = None
        self._sink: SS.DynHeartbeatSink | None = None
        self._learner_client = None
        self._trunk_transport: RelayLearnerTransport | None = None
        self._trunk_auth: LearnerTrunkAuth | None = None
        self._signer = None
        self._grant_channel: grpc.Channel | None = None
        self._grant_transport = None
        self._grant_relay_idx = 0
        self._hb_seq = 0
        self._evl_channel: grpc.Channel | None = None
        self._evl_stub: pb_grpc.BackboneStub | None = None
        self._run_object: dict[str, Any] = {}
        self._binding: dict[str, Any] = {}
        self._grant_seq = 0
        self._active_grants: deque[dict[str, Any]] = deque()
        # Sealed grant retry rule (mesh.participant.grant_retry); None keeps the earlier cadence.
        self._grant_policy = None
        self._grant_retry_due: float | None = None
        self._grant_work_due: bool = False
        self._session_live_t0: float = 0.0
        self._session_has_grant: bool = False
        self._routed_experts: set[int] = set()
        self._did_mid_grant_crash: bool = False
        self._journal_path = self.volume / "trunk_install_journal.jsonl"
        self._control_pubkey: bytes = b""
        self._canon_tls_pin: bytes = b""
        self._canon_members_by_name: dict[str, dict[str, Any]] = {}
        self._worker_t0: float = endpoints.shared_worker_t0 or time.monotonic()
        self._sealed_density: float = float(behavior.density)
        self._sealed_debt_ratio: float = float(behavior.debt_density_ratio)
        self._sealed_density_policy: bool = False
        self._sealed_declare_nominal: bool = False
        self._seen_receipt_keys: set[tuple[int, int]] = set()
        self._reads = None
        self._join_fanout = 0                 # sealed relay_tier_policy.wide_area.join_fanout (0: one after the other)
        self._ahead: dict[str, _Ahead] = {}   # connections being opened beside the join
        # Sealed wide_area.relay_band_ms: this learner's own measurement of its round trip to every relay
        # (None: relays by a hash of the key, as before). Kept over rejoins.
        self._latency = None
        self._latency_keep = 3                # sealed nearest_relays: the trunk lane's relays
        self._latency_period_s = 0.0          # sealed relay_probe_s (0: measured at the join only)
        self._latency_next = 0.0
        self._latency_task: _Ahead | None = None
        self._grant_shared = False            # the grant lane rides on the pool's connection (not closed here)
        self._keep_canon_connections = False  # a sealed wide area block: corpus connections kept between blocks
        self._canon_conns: dict[str, Any] = {}

    # Defaults of the latency lane's state for an object built without __init__ (some tests build the learner
    # with __new__ and set only what their path reads): everything off, as without the sealed keys.
    _join_fanout = 0
    _latency = None
    _latency_keep = 3
    _latency_period_s = 0.0
    _latency_next = 0.0
    _latency_task = None
    _grant_shared = False
    _keep_canon_connections = False
    _ahead: dict = {}             # replaced per object in __init__; read-only here
    _canon_conns: dict = {}       # the same

    _EVL_CHANNEL_OPTIONS = [
        ("grpc.max_send_message_length", 64 * 1024 * 1024),
        ("grpc.max_receive_message_length", 64 * 1024 * 1024),
    ]

    def _start_ahead(self, fanout: int, new_pool, nid: int) -> None:
        """Open, beside the join, the connections it will use (sealed wide_area.join_fanout)."""
        import grpc as _grpc

        from mesh.runtime.backbone.tls import make_grpc_channel
        from mesh.runtime.backbone.trunk_transport import open_channels

        def connected(endpoint: str, options=None):
            channel = make_grpc_channel(endpoint, options=options) if options else make_grpc_channel(endpoint)
            future = _grpc.channel_ready_future(channel)
            try:
                future.result(timeout=10.0)
            except _grpc.FutureTimeoutError:
                pass
            finally:
                future.cancel()
            return channel

        self._drop_ahead()
        relays = list(self.endpoints.trunk_relays)
        latency = self._latency
        if latency is not None and relays:
            # Sealed relay_band_ms: every relay is measured now (all at once); the trunk lane keeps its
            # channels to the nearest, and the pool connects a client to every relay because the nearest is
            # not known yet. The grant and expert lanes then ride on the nearest relay's two connections.
            from mesh.participant import relay_latency as _relay_latency
            par = max(int(fanout), 8)
            keepn = self._latency_keep

            def pool_to_all():
                pool = new_pool(fanout)
                pool.open_clients(relays, parallel=par)
                return pool

            self._ahead["pool"] = _Ahead(pool_to_all, "join-ahead-pool")
            self._ahead["trunk"] = _Ahead(
                lambda: _relay_latency.measure_endpoints(latency, relays, parallel=par, keep=lambda order: order[:keepn]),
                "join-ahead-measure")
            return
        self._ahead["pool"] = _Ahead(lambda: new_pool(fanout), "join-ahead-pool")
        if relays:
            self._ahead["trunk"] = _Ahead(lambda: open_channels(relays, parallel=fanout), "join-ahead-trunk")
            mine = relays[nid % len(relays)]
            if self.behavior.enable_grants:
                self._ahead["grant"] = _Ahead(lambda: connected(mine), "join-ahead-grant")
            if self.behavior.enable_experts:
                self._ahead["evl"] = _Ahead(lambda: connected(mine, self._EVL_CHANNEL_OPTIONS), "join-ahead-evl")

    # ---- sealed relay_band_ms: relays by this learner's own measured round trip -----------------
    def _extra(self) -> dict:
        extra = getattr(self.telemetry, "extra", None)
        if extra is None:
            extra = self.telemetry.extra = {}
        return extra

    def _relays_in_use(self) -> list[str]:
        """Every relay endpoint, nearest first (the plain list when nothing is measured)."""
        relays = list(self.endpoints.trunk_relays)
        return self._latency.order(relays) if self._latency is not None else relays

    def _note_session_relay(self, _proof: bytes, peer: bytes) -> None:
        """Telemetry: the relay the session is on, each time it changes, with its measured round trip."""
        try:
            endpoint = str(self._pool.endpoint(bytes(peer))) if self._pool is not None else ""
        except Exception:  # noqa: BLE001
            endpoint = ""
        rows = self._extra().setdefault("session_relays", [])
        if rows and rows[-1][1] == endpoint:
            return
        rtt = self._latency.rtt_ms(endpoint) if self._latency is not None else None
        if len(rows) < 64:
            rows.append([round(time.monotonic() - self._worker_t0, 1), endpoint, None if rtt is None else round(rtt, 1)])

    def _latency_tick(self) -> None:
        """Once per step: start the periodic measurement when it is due (on a thread of its own: it opens a
        channel to every relay), and when one has finished follow it: the session, the grant lane and the
        expert lane go back to the nearest relay if theirs is a whole band farther or has failed."""
        latency = self._latency
        if latency is None or self._latency_period_s <= 0:
            return
        now = time.monotonic()
        task = self._latency_task
        if task is None:
            if now >= self._latency_next:
                from mesh.participant import relay_latency as _relay_latency
                relays = list(self.endpoints.trunk_relays)
                self._latency_next = now + self._latency_period_s
                self._latency_task = _Ahead(
                    lambda: _relay_latency.measure_endpoints(latency, relays, parallel=8), "relay-latency-measure")
            return
        if not task.done():
            return
        self._latency_task = None
        try:
            task.take()
        except Exception as exc:  # noqa: BLE001
            self.telemetry.refusals_by_status[f"relay_measure:{type(exc).__name__}"] += 1
            return
        self._extra()["relay_rtt_ms"] = latency.snapshot()["rtt_ms"]
        order = self._relays_in_use()
        client, pool = self._learner_client, self._pool
        if client is not None and pool is not None and not self._active_grants:
            try:
                current = str(pool.endpoint(client.active_relay))
                if latency.nearer_than(current, order) is not None:
                    from mesh.participant import relay_latency as _relay_latency
                    peers = _relay_latency.order_peers(latency, pool, list(pool.peers()))
                    client.set_relays(peers)
                    client.reopen_on(peers[0])
                    self._extra()["session_moves_nearer"] = int(self._extra().get("session_moves_nearer", 0)) + 1
            except Exception as exc:  # noqa: BLE001 - stay where the session is
                self.telemetry.refusals_by_status[f"relay_move:{type(exc).__name__}"] += 1
        if self._grant_shared and self._grant_transport is not None and order:
            in_use = self._grant_endpoint
            if latency.nearer_than(in_use, order) is not None:
                self._use_grant_relay(order[0])
        if getattr(self, "_evl_relay", None) and self._evl_stub is not None and self._trunk_transport is not None and order:
            if latency.nearer_than(self._evl_relay, order) is not None:
                self._evl_relay = order[0]
                self._evl_stub = self._trunk_transport.stub_for(self._evl_relay)

    def _evl_relay_failed(self, exc) -> None:
        """Sealed relay_band_ms: the expert lane's relay did not answer: rank it last, take the next nearest."""
        if self._latency is None or not getattr(self, "_evl_relay", None) or self._trunk_transport is None:
            return
        if exc.code() not in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
            return
        self._latency.note_failed(self._evl_relay)
        self._evl_relay = self._relays_in_use()[0]
        self._evl_stub = self._trunk_transport.stub_for(self._evl_relay)

    def _use_grant_relay(self, endpoint: str) -> None:
        """Sealed relay_band_ms: the grant lane on the pool's connection to ``endpoint``."""
        from mesh.data.trainer import GrpcGrantTransport

        self._grant_endpoint = str(endpoint)
        self._grant_channel, self._grant_shared = self._pool.client_for_endpoint(endpoint).channel, True
        self._grant_transport = GrpcGrantTransport(
            self._grant_channel,
            self._signer.sign,
            timeout_s=15.0,
            learner_proof_provider=(self._learner_client.proof if self._learner_client is not None else None),
        )

    def _drop_ahead(self) -> None:
        """Close what was opened beside a join that did not get to use it."""
        ahead, self._ahead = dict(self._ahead), {}
        for name, task in ahead.items():
            if name == "trunk":
                task.drop(lambda channels: [c.close() for c in channels.values()])
            else:
                task.drop(lambda thing: thing.close())

    def _catch_up_together(self, fanout: int) -> None:
        """The first catch-up with sealed wide_area.join_fanout: every fragment's head in ONE batched read,
        then the record of each fragment that has a version, ``fanout`` at a time. For a fragment whose
        head moved, what is read and what is done with it are those of ``_poll_single_fragment(fid,
        catchup=True)``; a fragment without an answer or with a stale mirror's answer takes that path itself."""
        fids = list(self.layouts)
        try:
            heads = self._trunk_transport.batch_heads(fids)
        except Exception as exc:  # noqa: BLE001 - the path that asks fragment by fragment
            self.telemetry.refusals_by_status[f"trunk_batch_heads:{type(exc).__name__}"] += 1
            heads = {}
        one_by_one, moved = [], []
        for fid in fids:
            head = heads.get(int(fid))
            if head is None or getattr(head, "stale", False):
                one_by_one.append(fid)      # no answer, or a mirror behind its home: ask as before
                continue
            if head.known and int(head[0]) > self._frag_version[fid]:
                self._frag_version[fid] = int(head[0])
                self._frag_cov[fid] = None
                if head[1]:
                    self._frag_digest[fid] = str(head[1])
                if head.term:
                    self._frag_term[fid] = int(head.term)
                self.telemetry.fragment_versions[fid] = self._frag_version[fid]
                moved.append(fid)
            # else: a fresh answer that names nothing newer than what is held (at a run's start: nothing
            # published yet). The fragment-by-fragment path then asks for records after the held version,
            # which that same head says do not exist; the periodic poll asks again in its turn.
        if moved:
            gate = threading.Semaphore(max(1, int(fanout)))

            def plan(fid: int) -> None:
                with gate:
                    self._read_coverage_plan(fid)

            threads = [threading.Thread(target=plan, args=(fid,), name="join-plan", daemon=True) for fid in moved]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        for fid in one_by_one:
            if self.stop_event.is_set():
                return
            self._poll_single_fragment(fid, catchup=True)

    def _sleep(self, seconds: float) -> bool:
        """Sleep up to ``seconds``; returns True if stop_event fired."""
        if seconds <= 0:
            return self.stop_event.is_set()
        return self.stop_event.wait(seconds)

    def _net_impair(self) -> bool:
        """Simulate configured network delay / packet loss. Returns True if packet dropped."""
        if self.behavior.network_delay_s > 0:
            if self._sleep(self.behavior.network_delay_s):
                return True
        if self.behavior.packet_loss_prob > 0 and self._rng.random() < self.behavior.packet_loss_prob:
            return True
        return False

    def _signed_relay_set(self):
        """The relay set of the newest control head this learner could verify (fetched over the
        connection its sidecar opened); the relay pool follows it. None when no head is usable."""
        keeper, pool = self._keeper, self._pool
        if keeper is None:
            return None
        try:
            keeper.deadline = time.monotonic() + 15.0
            acc = keeper.adopt()
        except Exception:  # noqa: BLE001 - keep the head already held
            acc = keeper.current()
        if acc is None:
            return None
        if pool is not None:
            try:
                pool.set_relay_set(acc.relay_set)
            except Exception:  # noqa: BLE001
                pass
        return acc.relay_set

    def _request_admission(
        self,
        seed: bytes,
        pubkey: bytes,
        run_object: Mapping[str, Any],
    ) -> tuple[bytes, bytes]:
        """Request dynamic validator-quorum admission over verified TLS (zero pre-sealed identities)."""
        from mesh.control import open_admission as _OA

        # None unless the run seals attestation. Called on the class: this function is also driven with a
        # bare stand-in for the learner (tests/control/_join_client_proc.py), which has no methods.
        att_digest = SyntheticLearner._attest_for_admission(self, seed, run_object)
        req_bytes = _OA.build_admission_request(
            run_object=dict(run_object),
            node_seed=bytes(seed),
            capacity_class=self.behavior.capacity_class,
            **({"attestation_digest": att_digest} if att_digest is not None else {}),
        )
        # The service answers 429 or 503 to a request it has not processed (its rate per address, its
        # worker pool): the same request is made again after a wait, inside a total budget.  Any
        # other answer is final (mesh.control.open_admission_cli.call_with_admission_retry).
        from mesh.control.open_admission_cli import ADMIT_RETRY_BUDGET_S, call_with_admission_retry, retry_after_seconds

        def _ask() -> tuple[int, dict[str, Any], float | None]:
            _code, _resp = _http_json(
                f"{self.endpoints.admission_url.rstrip('/')}/admit",
                {
                    "admission_request_b64": base64.b64encode(req_bytes).decode("ascii"),
                    "node_pubkey_hex": pubkey.hex(),
                    "capacity_class": self.behavior.capacity_class,
                    "incarnation_min": 1,
                    "incarnation_max": 256,
                    **({"attestation_digest_b64": base64.b64encode(att_digest).decode("ascii")}
                       if att_digest is not None else {}),
                },
                timeout_s=20.0,
                tls_sha256=self.endpoints.admission_tls_sha256 or None,
                source_ip=self.behavior.source_ip,
            )
            return int(_code), _resp, retry_after_seconds(None, _resp)

        def _retried(_code: int, _calls: int, _wait: float) -> None:
            self.telemetry.refusals_by_status[f"admit_retry:HTTP_{_code}"] += 1

        code, resp, _calls = call_with_admission_retry(
            _ask, budget_s=float(getattr(self.behavior, "admit_retry_budget_s", ADMIT_RETRY_BUDGET_S)),
            on_retry=_retried,
        )
        if code != 200 or not resp.get("ok"):
            status = str(resp.get("status") or f"HTTP_{code}")
            self.telemetry.refusals_by_status[f"admit:{status}"] += 1
            raise DynError(D.REFUSED_AUTH, f"validator admission refused ({status}): {resp.get('error')}")
        rec_bytes = base64.b64decode(resp["record_b64"])
        tok_bytes = base64.b64decode(resp["join_token_b64"])
        rec_path = self.volume / "admit-record.cbor"
        fd_rec = os.open(rec_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd_rec, "wb") as fh:
            fh.write(rec_bytes)
        tok_path = self.volume / "join.token"
        fd = os.open(tok_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(tok_bytes)
        return rec_bytes, tok_bytes

    def _attest_for_admission(self, seed: bytes, run_object: Mapping[str, Any]) -> bytes | None:
        """Sealed attestation only: copy this learner's attestation config into its volume (once) and run
        the admission exchange with the validators. None: not sealed, or no config (class none)."""
        from mesh.control import attestation as _ATT
        if not _ATT.is_enabled(run_object):
            return None
        from mesh.participant.attest import client as _AC
        self._protected_start(run_object)       # sealed learner_protection only; refuses by name
        src_dir = Path(self.behavior.attestation_dir) if self.behavior.attestation_dir else None
        cfg_path = self.volume / _AC.CONFIG_FILE
        if src_dir is not None:
            src = next((p for p in (src_dir / f"{self.behavior.label}.json", src_dir / "default.json") if p.is_file()), None)
            if src is not None:
                cfg = json.loads(src.read_bytes())
                cfg.setdefault("base_dir", str(src_dir if cfg.get("kind") != _ATT.CLASS_SOFTWARE else self.volume))
                cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")

        def _post(path: str, body: Mapping[str, Any]) -> Mapping[str, Any]:
            _code, _resp = _http_json(f"{self.endpoints.admission_url.rstrip('/')}{path}", body, timeout_s=30.0,
                                      tls_sha256=self.endpoints.admission_tls_sha256 or None)
            return _resp
        hook = None
        if self.behavior.attestation_fault == "relayed_quote":
            # the attacker presents evidence a machine made for ANOTHER session (other qualifying data)
            def hook(attestor: Any) -> Any:
                real = attestor.evidence
                attestor.evidence = lambda q, renewal: real(os.urandom(32), renewal=renewal)
                return attestor
        try:
            digest = _AC.admission_digest_for(self.volume, run_object=run_object, node_seed=bytes(seed), post=_post,
                                              **({"attestor_hook": hook} if hook is not None else {}),
                                              **({"runtime": self._forged_runtime(run_object)}
                                                 if self.behavior.protection_fault == "forged_commitment" else {}))
        except RuntimeError as exc:
            self.telemetry.refusals_by_status["attest:refused"] += 1
            self.telemetry.trust["admission_refused"] = str(exc)[:600]
            raise DynError(D.REFUSED_AUTH, str(exc)) from None
        return digest

    def _protected_start(self, run_object: Mapping[str, Any]) -> None:
        """Sealed learner_protection only: THE protected start of this process (the same function the real
        learner boot calls), over this learner's installed bundle."""
        from mesh.control import learner_protection as _LP
        if _LP.optional(run_object) is None or self.behavior.protection_fault == "forged_commitment":
            return
        from mesh.participant.protect import start as _PS
        try:
            st = _PS.begin(run_object, bundle_root=self.behavior.bundle_root or None)
        except _PS.ProtectionRefused as exc:
            self.telemetry.refusals_by_status[f"protect:{exc.reason}"] += 1
            self.telemetry.trust["protect_refused"] = exc.reason
            raise DynError(D.REFUSED_AUTH, str(exc)) from None
        self._protected = st
        self.telemetry.trust["protect"] = st.status()

    def _forged_runtime(self, run_object: Mapping[str, Any]) -> Any:
        """An ATTACKER's runtime component: no protection library runs here; the commitment is made by hand
        with the Python fallback's code, claims the release's protection class and bundle digest."""
        from mesh.sim.adversary import forged_guard
        return forged_guard.ForgedRuntime(run_object, bundle_root=self.behavior.bundle_root)

    def _attach_attestation(self, learner_client: Any, seed: bytes, run_object: Mapping[str, Any]) -> None:
        """Sealed attestation only: this learner's continuity chain on its session (unless its fault is to
        never renew)."""
        from mesh.participant.attest import client as _AC
        if self.behavior.attestation_fault == "no_renewal":
            return
        chain = _AC.attach_continuity(learner_client, self.volume, run_object=run_object, node_seed=bytes(seed))
        if chain is not None and self.behavior.attestation_fault == "forged_renewal":
            real = chain.attestor.evidence
            chain.attestor.evidence = lambda q, renewal: real(os.urandom(32), renewal=renewal)
        if chain is not None and self.behavior.attestation_fault == "replayed_renewal":
            # one honest renewal; from then on the SAME envelope is sent again at every renewal
            honest, kept = chain.renew, {}

            def _replay(challenge: Mapping[str, Any]) -> bytes:
                if "raw" not in kept:
                    kept["raw"] = honest(challenge)
                    return kept["raw"]
                self.telemetry.trust["replayed_renewals"] = int(self.telemetry.trust.get("replayed_renewals", 0)) + 1
                return kept["raw"]
            chain.renew = _replay
        self._attestation_chain = chain

    def _release_admission(self) -> None:
        if not self.telemetry.participant_id:
            return
        try:
            payload: dict[str, Any] = {"participant_id": self.telemetry.participant_id}
            if self._identity is not None and self._run_object:
                from mesh.control import open_admission as _OA

                rel_bytes = _OA.build_release_request(
                    run_object=dict(self._run_object),
                    node_seed=bytes(self._identity.seed),
                )
                payload["release_request_b64"] = base64.b64encode(rel_bytes).decode("ascii")
            _http_json(
                f"{self.endpoints.admission_url.rstrip('/')}/release",
                payload,
                timeout_s=5.0,
                tls_sha256=self.endpoints.admission_tls_sha256 or None,
                source_ip=self.behavior.source_ip,
            )
        except Exception:
            pass

    def _boot_and_join(self, *, is_rejoin: bool = False) -> None:
        t0 = time.monotonic()
        _t0_unix_ms = time.time() * 1000.0
        ident = NodeIdentity.start(self.volume)
        self._identity = ident
        seed = bytes(ident.seed)
        pubkey = bytes(ident.node_pubkey)
        pid = ids.participant_id(pubkey)
        nid = node_id_for_pubkey(pubkey)
        self.telemetry.participant_id = pid
        self.telemetry.node_id = nid

        # 1. Real trust anchors & HeadKeeper verification over pxp2p sidecar
        dyn_dir = self.volume / "dyn"
        dyn_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        discovery = DiscoveryClient(self.endpoints.sidecar_ctl, timeout=20.0)
        if self.endpoints.shared_trust_anchors is not None:
            anchors = self.endpoints.shared_trust_anchors
        else:
            root = SS.read_image_root(self.endpoints.trust_dir)
            anchors = _fetch_anchors_with_retry(root, discovery, self.stop_event)
        binding = anchors.binding
        self._binding = dict(binding)

        keeper = SS.HeadKeeper(
            anchors,
            discovery,
            floor_path=dyn_dir / SS.HEAD_FLOOR_FILE,
            store=SS.ClosureStore(dyn_dir / SS.CLOSURE_DIR),
            supported_run_versions=(1, 2),
        )
        keeper.cancel = self.stop_event
        keeper.deadline = time.monotonic() + 60.0
        # t0_unix_ms is the wall time the join began (not a duration): a trace of the learner's link is cut by it
        _ph = {"anchors": (time.monotonic() - t0) * 1000.0, "t0_unix_ms": _t0_unix_ms} if not is_rejoin else None
        _t_ph = time.monotonic()
        accepted = None
        for _ in range(40):
            if self.stop_event.is_set():
                return
            try:
                accepted = keeper.adopt()
                break
            except DynError as exc:
                self.telemetry.refusals_by_status[f"head:{exc.status.name}"] += 1
                if self._sleep(0.25):
                    return
        if accepted is None:
            raise DynError(D.RETRY_UNAVAILABLE, "unable to adopt initial ControlHead")
        self._keeper = keeper
        if _ph is not None:
            _ph["adopt_head"] = (time.monotonic() - _t_ph) * 1000.0
            _t_ph = time.monotonic()
        self._run_object = dict(accepted.run_object)
        ro = self._run_object
        timing = dict(ro["timing"])
        self._control_pubkey = bytes(anchors.control_pubkey)

        # Read sealed corpus TLS pin & verified signed canon manifest
        cc = ro.get("canon_corpus") if isinstance(ro.get("canon_corpus"), Mapping) else {}
        if cc and cc.get("server_tls_sha256"):
            raw_pin = cc["server_tls_sha256"]
            self._canon_tls_pin = bytes.fromhex(raw_pin) if isinstance(raw_pin, str) else bytes(raw_pin)
        if self.endpoints.shared_canon_manifest is not None:
            self._canon_members_by_name = {
                str(m["member"]): m for m in (self.endpoints.shared_canon_manifest.get("members") or ())
            }
        elif self.endpoints.canon_signed_manifest_path and Path(self.endpoints.canon_signed_manifest_path).is_file():
            from mesh.data.canon_trust import verify_canon_manifest

            man_obj, _ver = verify_canon_manifest(
                Path(self.endpoints.canon_signed_manifest_path).read_bytes(),
                control_pubkey=self._control_pubkey,
                run_object=ro,
            )
            self._canon_members_by_name = {str(m["member"]): m for m in (man_obj.get("members") or ())}

        # Read sealed trunk policy parameters directly from the adopted RunObject
        lth = ro.get("legacy_trunk_home") if isinstance(ro.get("legacy_trunk_home"), Mapping) else {}
        if lth:
            if lth.get("density_schedule"):
                try:
                    self._sealed_density = float(str(lth["density_schedule"]).split(",")[0].split(":")[1])
                except Exception:
                    pass
            if bool(lth.get("debt_lane", False)) and lth.get("debt_density_ratio") is not None:
                self._sealed_debt_ratio = float(lth["debt_density_ratio"])
            else:
                self._sealed_debt_ratio = 0.0
            self._sealed_density_policy = bool(lth.get("density_policy", False))
            self._sealed_declare_nominal = bool(lth.get("declare_nominal", False))

        from mesh.participant.rpc import client_factory as _relay_client_factory

        def _new_pool(fanout: int = 0):
            return SS.RelayPool(
                accepted.relay_set,
                selection=ro.get("selection") or None,
                seed=int.from_bytes(ids.sha256(pubkey)[:8], "big"),
                rpc_factory=_relay_client_factory(ro),   # the run's sealed connection deadline, if any
                **({"fanout": fanout} if fanout else {}),
            )

        from mesh.control import wide_area as _wide_area
        self._join_fanout = _fan = int(_wide_area.value(ro, "join_fanout") or 0)
        from mesh.runtime.backbone import trunk_transport as _trunk_transport_mod
        _trunk_transport_mod.use_keepalive(_wide_area.keepalive_options(ro))    # the sealed keepalive, if any
        from mesh.participant import relay_latency as _relay_latency
        if self._latency is None:
            self._latency = _relay_latency.for_run(ro, key=pubkey)
            self._latency_keep = int(_wide_area.value(ro, "nearest_relays") or 3)
            self._latency_period_s = float(_wide_area.value(ro, "relay_probe_s") or 0)
        if _fan or self._latency is not None:
            # Sealed join_fanout: what the join needs later and can be opened now is opened beside the
            # admission request: the pool's relay clients, the trunk lane's channel to every relay, and the
            # grant and expert channels. The same objects as the path below builds one after the other.
            self._start_ahead(_fan, _new_pool, nid)

        # 2. Dynamic validator admission (NEVER pre-sealed! Ed25519 PoP signed request)
        if _ph is not None:
            _ph["manifest_and_policy"] = (time.monotonic() - _t_ph) * 1000.0
            _t_ph = time.monotonic()
        _admit_rec, join_token = self._request_admission(seed, pubkey, ro)
        if _ph is not None:
            _ph["admission"] = (time.monotonic() - _t_ph) * 1000.0
            _t_ph = time.monotonic()

        # 3. Real RelayPool & DynJoin.Join
        pool = self._ahead.pop("pool").take() if "pool" in self._ahead else _new_pool()
        self._pool = pool

        floor_path = dyn_dir / SS.PARTICIPANT_FLOOR_FILE
        floor = SS.read_participant_floor(floor_path, binding["run_genesis_id"])
        pkg = bytes(self.endpoints.package_digest)
        from mesh.control import learner_tier as _LT

        tier_enabled = _LT.is_enabled(ro)
        learner_client = None
        if tier_enabled:
            # Two-tier learner entry: skip DynJoin.Join completely (0 part/pterm/session/lease rows).
            from mesh.participant.learner_session import LearnerSessionClient

            incarnation = max(
                1,
                int(ident.launch_generation),
                floor + 1 if floor >= int(ident.launch_generation) else int(ident.launch_generation),
            )
            signer = SS.make_signer(seed, binding, incarnation=incarnation, package_digest=pkg)
            self._signer = signer
            pool.set_signer(signer)
            raw_peers = list(pool.peers())
            if self.endpoints.learner_relays_only:
                raw_peers = learner_relays(raw_peers, pool.endpoint, self.endpoints.trunk_relays)
            rot = int.from_bytes(ids.sha256(pubkey)[:4], "big") % len(raw_peers)
            relays_list = raw_peers[rot:] + raw_peers[:rot]
            if self._latency is not None:
                if "trunk" in self._ahead:
                    self._ahead["trunk"].wait()       # the measurement
                # nearest first by this learner's own measurement; a relay that is full refuses the session
                # (RELAY_BUSY) and the session client takes the next of this list
                relays_list = _relay_latency.order_peers(self._latency, pool, raw_peers)
            if self.endpoints.bench_relay:
                relays_list = bench_relay_first(relays_list, pool.endpoint, self.endpoints.bench_relay)
            learner_client = LearnerSessionClient(
                ro,
                seed=seed,
                incarnation=incarnation,
                relays=relays_list,
                admission_record=_admit_rec,
                pool=pool,
                signer=signer,
                **({"on_proof_update": self._note_session_relay} if self._latency is not None else {}),
            )
            self._attach_attestation(learner_client, seed, ro)      # a no-op unless the run seals attestation
            learner_client.heartbeat()
            SS.write_participant_floor(floor_path, binding["run_genesis_id"], incarnation)
            self._learner_client = learner_client
            if self._latency is not None:
                # every relay was connected to be measured: the session's relay and the nearest ones are kept
                pool.close_clients_except([pool.endpoint(learner_client.active_relay),
                                           *self._relays_in_use()[:self._latency_keep]])
            self._keep_canon_connections = _wide_area.settings(ro) is not None
            if _wide_area.settings(ro) is not None:
                # A run sealed for wide area links: the session is renewed from a thread of its own, as the
                # production supervisor renews it beside the training (its own 3 s loop). Without it this
                # simulated learner renews only between its blocking exchanges, which on a 300 ms link with
                # stalls are longer than the session lease.
                learner_client.start_keepalive()
            self.telemetry.incarnation = incarnation
            self.telemetry.joined = True
            if is_rejoin:
                self.telemetry.rejoins += 1
            self.telemetry.join_latency_ms = (time.monotonic() - t0) * 1000.0
            self._hb_seq = 0
            sink = SS.DynHeartbeatSink(
                pool,
                seed=seed,
                binding=binding,
                participant_id=pid,
                incarnation=incarnation,
                signer=signer,
                rank_count=int(ro["rank_count"]),
                timing_ms=timing,
                cancel=self.stop_event,
                learner_session_client=learner_client,
            )
            self._sink = sink
            self.telemetry.heartbeats_sent += 1
        else:
            request = PBoot.build_join_request(
                seed,
                **binding,
                launch_generation=int(ident.launch_generation),
                launch_nonce=bytes(ident.launch_nonce),
                expected_participant_floor=floor,
                protocol_version=PBoot.PROTOCOL_VERSION,
                package_digest=pkg,
            )
            join_signer = SS.make_signer(seed, binding, incarnation=0, package_digest=pkg, node_identity=ident)
            preimage = PBoot.join_preimage(request, join_token)

            class _JoinCtx:
                cancel = self.stop_event
                deadline_monotonic = time.monotonic() + 60.0

            reply = PBoot.run_join(
                pool,
                signed_rpc_auth=join_signer.sign("Join", preimage),
                join_request=request,
                join_token=join_token,
                ctx=_JoinCtx(),
                retry_interval_s=0.3,
                resign=lambda: join_signer.sign("Join", preimage),
            )
            outcome = PBoot.verify_join_reply(
                reply.body,
                control_pubkey=anchors.control_pubkey,
                trust=keeper.trust,
                binding=binding,
                participant_id=pid,
                node_pubkey=pubkey,
                launch_generation=int(ident.launch_generation),
                capacity_classes=set(ro["allowed_capacity_classes"]),
                fenced=SS.fenced_set(keeper.accepted, keeper.fetch),
            )
            SS.write_participant_floor(floor_path, binding["run_genesis_id"], int(ident.launch_generation))
            incarnation = int(outcome.reply["incarnation"])
            self.telemetry.incarnation = incarnation
            self.telemetry.joined = True
            if is_rejoin:
                self.telemetry.rejoins += 1
            self.telemetry.join_latency_ms = (time.monotonic() - t0) * 1000.0

            # 4. Real signer & DynHeartbeatSink (2 heartbeats with advancing progress -> training_entitled=True)
            signer = SS.make_signer(seed, binding, incarnation=incarnation, package_digest=pkg)
            self._signer = signer
            self._hb_seq = 0
            pool.set_signer(signer)
            sink = SS.DynHeartbeatSink(
                pool,
                seed=seed,
                binding=binding,
                participant_id=pid,
                incarnation=incarnation,
                signer=signer,
                rank_count=int(ro["rank_count"]),
                timing_ms=timing,
                cancel=self.stop_event,
            )
            self._sink = sink
            self._send_heartbeat(progress=0)
            self._send_heartbeat(progress=1)

        # 4b. Real GrpcGrantTransport for DynGrant.Issue / DynGrant.Complete
        if self.behavior.enable_grants and self.endpoints.trunk_relays:
            from mesh.data.trainer import GrpcGrantTransport
            from mesh.runtime.backbone.tls import make_grpc_channel

            self._grant_relay_idx = nid % len(self.endpoints.trunk_relays)
            grant_ep = self.endpoints.trunk_relays[self._grant_relay_idx]
            if self._latency is not None:
                # the nearest relay, over the connection the pool already has to it
                self._grant_relay_idx = 0
                grant_ep = self._grant_endpoint = self._relays_in_use()[0]
                self._grant_channel, self._grant_shared = pool.client_for_endpoint(grant_ep).channel, True
            else:
                self._grant_shared = False
                self._grant_channel = (self._ahead.pop("grant").take() if "grant" in self._ahead
                                       else make_grpc_channel(grant_ep))
            self._grant_transport = GrpcGrantTransport(
                self._grant_channel,
                signer.sign,
                timeout_s=15.0,
                learner_proof_provider=(learner_client.proof if learner_client is not None else None),
            )

        from mesh.participant import grant_retry as _GR
        if _GR.enabled(ro):
            if self._grant_policy is None:
                # Its own random source: the learner's stream (step jitter, payloads) is not disturbed.
                self._grant_policy = _GR.IssueRetry(random.Random(f"grant-retry:{self.telemetry.label}:{self.telemetry.node_id}"))
        else:
            self._grant_policy = None
        self._grant_complete_rng = random.Random(f"grant-complete:{self.telemetry.label}:{self.telemetry.node_id}")
        self._grant_retry_due = None
        self._grant_work_due = self._grant_policy is not None   # a new session asks at its first step
        self._session_has_grant = False

        # 5. Real TrunkLearner transport & LearnerTrunkAuth (using proof under learner_tier; join.token otherwise)
        home_pubs = dict(self.endpoints.home_pubkeys)
        if not home_pubs and isinstance(ro.get("legacy_trunk_home"), dict):
            raw_hp = ro["legacy_trunk_home"].get("home_pubkeys") or {}
            home_pubs = {
                str(k): (bytes.fromhex(v) if isinstance(v, str) else bytes(v))
                for k, v in raw_hp.items()
            }
        oa_reader = None
        if self.behavior.fault_mode != "bad_auth":
            from mesh.runtime.backbone.trunk_auth import open_admission_reader_from_env
            oa_reader = (
                self.endpoints.open_admission_reader
                if self.endpoints.open_admission_reader is not None
                else open_admission_reader_from_env(ro)
            )
        # Sealed update_guards: cite completed grants in offers and sign the scalars (absent: neither).
        from mesh.guards import grant_citation as _GC
        _cite_pol = _GC.citation_policy(ro)
        self._citations = _GC.ledger_for(ro, pid, incarnation)
        self._trunk_auth = LearnerTrunkAuth(
            run_id=str(binding["run_id"]),
            participant_id=pid,
            node_id=nid,
            seed=seed,
            pubkey=pubkey,
            join_token_bytes=(None if tier_enabled else join_token),
            home_pubkeys=home_pubs,
            open_admission_reader=oa_reader,
            learner_proof_provider=(learner_client.proof if learner_client is not None else None),
            participant_incarnation=incarnation,
            require_home_signatures=LearnerTrunkAuth.needs_home_signatures(ro),   # hook of the security lane (F1)
            term_grants=LearnerTrunkAuth.term_grant_book(ro),   # hook of the security lane (sealed signed_terms)
            **({"bind_scalars": True} if _GC.scalars_bound(ro) else {}),
        )
        if oa_reader is not None:
            self._trunk_auth.verify_self_admission(incarnation=incarnation)
        self._trunk_transport = RelayLearnerTransport(
            list(self.endpoints.trunk_relays),
            run_id=str(binding["run_id"]),
            node_id=nid,
            timeout_s=30.0,
            max_attempts=3,
            backoff_s=0.25,
            backoff_max_s=3.0,
            blocking=True,
            shard_reads=True,
            prefer_local=False,
            auth=self._trunk_auth,
        )
        from mesh.runtime import trunk_seats as _trunk_seats
        if _trunk_seats.enabled(ro) and self._keeper is not None:
            # Sealed legacy_trunk_home.relay_ids: the trunk lane's relay list is every ACTIVE relay of
            # the relay set in the newest head this learner verified, not the list it was started with.
            self._seat_directory = _trunk_seats.SeatDirectory(ro, relay_set=self._signed_relay_set, poll_s=2.0)
            from mesh.runtime.backbone.trunk_transport import endpoint_order_for as _order
            # the same per-node rotation the fixed list gets, so learners do not all start at one relay
            self._trunk_transport.use_seats(
                source=lambda _d=self._seat_directory, _n=nid: _order(_d.endpoints(), _n, prefer_local=False))
            if self._latency is not None:
                self._trunk_transport.use_seats(
                    source=lambda _d=self._seat_directory: self._latency.order(_d.endpoints())[:self._latency_keep])
        elif self._latency is not None:
            # the trunk lane reads from and sends to the nearest relays; the list follows the measurement
            self._trunk_transport.use_seats(source=lambda: self._relays_in_use()[:self._latency_keep])
        if "trunk" in self._ahead:
            self._trunk_transport.adopt_channels(self._ahead.pop("trunk").take())
        if self.behavior.receipt_log_dir:
            self._trunk_transport.log_receipts_to(self.behavior.receipt_log_dir)

        # 6. EVL channel to a sharded relay for expert fold publication / peer installs
        if self.behavior.enable_experts and self.endpoints.trunk_relays:
            from mesh.runtime.backbone.tls import make_grpc_channel

            relay_ep = self.endpoints.trunk_relays[nid % len(self.endpoints.trunk_relays)]
            if self._latency is not None:
                # the expert lane rides on the trunk lane's connection to the nearest relay
                self._evl_channel = None
                self._evl_relay = self._relays_in_use()[0]
                self._evl_stub = self._trunk_transport.stub_for(self._evl_relay)
            else:
                self._evl_channel = (self._ahead.pop("evl").take() if "evl" in self._ahead
                                     else make_grpc_channel(relay_ep, options=self._EVL_CHANNEL_OPTIONS))
                self._evl_stub = pb_grpc.BackboneStub(self._evl_channel)

        if _ph is not None:
            _ph["join_call_to_transports"] = (time.monotonic() - _t_ph) * 1000.0
            _ph["join_call_done_at"] = float(self.telemetry.join_latency_ms)
            _t_ph = time.monotonic()
        # Catch up trunk fragment heads so late joiners start offering at the live version!
        self._poll_trunk_updates(initial_catchup=True)
        if _ph is not None:
            _ph["trunk_catch_up"] = (time.monotonic() - _t_ph) * 1000.0
            self.telemetry.first_join_phases_ms = _ph

    def _send_heartbeat(self, *, progress: int) -> None:
        if self._sink is None:
            return
        from types import SimpleNamespace

        self._hb_seq += 1
        report = SimpleNamespace(
            participant_id=self.telemetry.participant_id,
            incarnation=self.telemetry.incarnation,
            sequence=self._hb_seq,
            time_unix_ms=int(time.time_ns() // 1_000_000),
            rank_progress=[int(progress)] * int(self._sink.rank_count),
            **self._binding,
        )
        try:
            self._sink.submit(report)
            self.telemetry.heartbeats_sent += 1
        except DynError as exc:
            self.telemetry.refusals_by_status[f"hb:{exc.status.name}"] += 1
            self.telemetry.session_lapses += 1
        except Exception as exc:
            self.telemetry.refusals_by_status[f"hb:{type(exc).__name__}"] += 1
            self.telemetry.session_lapses += 1

    def _fetch_and_verify_canon_block(self, member: str, block_idx: int) -> bool:
        """Fetch ONE assigned corpus block over PINNED TLS and verify its CNBK frame,
        zstd decompression, SHA-256, and Merkle inclusion proof against the sealed manifest."""
        if not self.endpoints.canon_urls or self._identity is None:
            return False
        if not self._canon_tls_pin:
            self.telemetry.errors.append("canon_tls_pin_missing")
            self.telemetry.refusals_by_status["canon:no_tls_pin"] += 1
            return False
        member_row = self._canon_members_by_name.get(str(member))
        if member_row is None:
            self.telemetry.errors.append(f"canon_unknown_member:{member}")
            self.telemetry.refusals_by_status["canon:unknown_member"] += 1
            return False

        import http.client
        from urllib.parse import urlparse
        from mesh.data.canon_server import parse_block_frame
        from mesh.data.canon_trust import verify_block_commitment
        from mesh.data.canon_zstd import decompress as zstd_decompress

        n_urls = len(self.endpoints.canon_urls)
        start_idx = (self.telemetry.node_id + int(block_idx)) % n_urls
        block_path = f"/v1/block/{member}/{int(block_idx)}"

        last_err = ""
        for attempt in range(n_urls):
            url_base = self.endpoints.canon_urls[(start_idx + attempt) % n_urls].rstrip("/")
            parsed = urlparse(url_base)
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or 443
            # one TLS client context for the process (as before: the peer is verified by its pinned
            # certificate hash below); a context per block loaded the host's authorities each time
            from mesh.sim.validator_node import _pinned_client_context
            ctx = _pinned_client_context()
            # A run sealed for wide area links: the connection to a corpus server is KEPT between blocks, as
            # the production client keeps it (mesh/data/canon_stream.py); a connection per block is three
            # round trips before the request. Its certificate was checked against the pin when it was made.
            keep = self._keep_canon_connections
            conn = self._canon_conns.pop(url_base, None) if keep else None
            kept = conn is not None
            if conn is None:
                conn = http.client.HTTPSConnection(host, port, timeout=10.0, context=ctx)
            try:
                if not kept:
                    conn.connect()
                    if conn.sock is None:
                        raise ConnectionError(f"TLS connect failed for {url_base}")
                    der = conn.sock.getpeercert(binary_form=True)
                    if not der or hashlib.sha256(der).digest() != self._canon_tls_pin:
                        raise ssl.SSLError(f"TLS certificate pin mismatch for {url_base}")
                headers = sign_block_http_request(
                    method="GET",
                    path=block_path,
                    node_seed=bytes(self._identity.seed),
                    incarnation=self.telemetry.incarnation,
                    binding=self._binding,
                    timestamp_ms=int(time.time_ns() // 1_000_000),
                    nonce=os.urandom(12).hex(),
                )
                if not keep:
                    headers["Connection"] = "close"
                try:
                    conn.request("GET", block_path, headers=headers)
                    resp = conn.getresponse()
                    raw_frame = resp.read()
                except (OSError, http.client.HTTPException):
                    if not kept:
                        raise
                    # the kept connection had been closed by the server (its idle time): once more on a new one
                    conn.close()
                    kept = False
                    conn = http.client.HTTPSConnection(host, port, timeout=10.0, context=ctx)
                    conn.connect()
                    der = conn.sock.getpeercert(binary_form=True) if conn.sock is not None else None
                    if not der or hashlib.sha256(der).digest() != self._canon_tls_pin:
                        raise ssl.SSLError(f"TLS certificate pin mismatch for {url_base}")
                    conn.request("GET", block_path, headers=headers)
                    resp = conn.getresponse()
                    raw_frame = resp.read()
                if keep and resp.status == 200 and not resp.will_close:
                    if "_canon_conns" not in self.__dict__:
                        self._canon_conns = {}
                    self._canon_conns[url_base], conn = conn, None      # kept for the next block
                if resp.status != 200:
                    self.telemetry.refusals_by_status[f"canon_http:{resp.status}"] += 1
                    last_err = f"HTTP {resp.status}"
                    continue
                self.telemetry.corpus_blocks_fetched += 1
                self.telemetry.corpus_bytes_fetched += len(raw_frame)
                blk_ntok, blk_sha256, blk_class, _entries, entries_wire, zstd_view, proof_obj, end = parse_block_frame(
                    raw_frame, 0
                )
                if end != len(raw_frame):
                    raise ValueError(f"trailing bytes in CNBK frame ({len(raw_frame) - end})")
                raw_tokens = zstd_decompress(bytes(zstd_view), expected_size=int(blk_ntok) * 4)
                verify_block_commitment(
                    member_row=member_row,
                    block_idx=int(block_idx),
                    blk_ntok=int(blk_ntok),
                    blk_sha256=blk_sha256,
                    blk_class=int(blk_class),
                    entries_wire=entries_wire,
                    raw_tokens=raw_tokens,
                    proof_obj=proof_obj,
                    control_pubkey=self._control_pubkey,
                    run_object=self._run_object,
                )
                self.telemetry.corpus_blocks_verified += 1
                return True
            except ssl.SSLError as exc:
                self.telemetry.refusals_by_status["canon:tls_pin_mismatch"] += 1
                self.telemetry.errors.append(f"canon_tls_pin: {exc}")
                return False
            except DynError as exc:
                self.telemetry.refusals_by_status[f"canon_verify:{exc.status.name}"] += 1
                self.telemetry.errors.append(f"canon_verify: {exc}")
                return False
            except Exception as exc:
                self.telemetry.refusals_by_status[f"canon:{type(exc).__name__}"] += 1
                last_err = f"{type(exc).__name__}: {exc}"
            finally:
                try:
                    if conn is not None:
                        conn.close()
                except Exception:
                    pass
        if last_err:
            self.telemetry.refusals_by_status["canon:all_urls_failed"] += 1
        return False

    def _issue_grant_once(self) -> tuple[bool, Any, int]:
        """One DynGrant.Issue for the next request sequence. Returns (granted, status, server retry
        hint in ms); status is None when the request failed without a protocol status."""
        pid = self.telemetry.participant_id
        inc = self.telemetry.incarnation
        outcome: tuple[bool, Any, int] = (False, None, 0)
        if not getattr(self, "_grant_issue_first_t0", 0.0):
            self._grant_issue_first_t0 = time.monotonic()
            self._grant_issue_attempts = 0
            self._grant_issue_fail_ms = 0.0
        self._grant_issue_attempts = int(getattr(self, "_grant_issue_attempts", 0)) + 1
        t0 = time.monotonic()
        try:
            req_body = {
                "participant_id": pid,
                "incarnation": inc,
                "request_seq": self._grant_seq,
            }
            reply = self._grant_transport("Issue", req_body)
            dt_ms = (time.monotonic() - t0) * 1000.0
            self.telemetry.grant_latencies_ms.append(dt_ms)
            if len(self.telemetry.grant_latencies_ms) > 256:
                self.telemetry.grant_latencies_ms = self.telemetry.grant_latencies_ms[-256:]
            if reply.ok:
                outcome = (True, getattr(reply, "status", None), 0)
                self._grant_transport.acknowledge("Issue", req_body)
                self._grant_seq += 1
                self.telemetry.grants_issued += 1
                gdoc = dict(reply.body) if isinstance(reply.body, Mapping) else {}
                rng = gdoc.get("range") if isinstance(gdoc.get("range"), Mapping) else None
                if rng is None and self._reads is not None and gdoc.get("range_id"):
                    try:
                        rng = self._reads.lookup_range(str(gdoc["range_id"]))
                        gdoc["range"] = rng
                    except Exception as exc:
                        self.telemetry.refusals_by_status[f"grant_lookup:{type(exc).__name__}"] += 1
                now_ok = time.monotonic()
                first_t0 = float(getattr(self, "_grant_issue_first_t0", t0))
                gdoc["_trace"] = {
                    "first_issue_t0": first_t0,
                    "issue_ok_t": now_ok,
                    "issue_wall_ms": (now_ok - first_t0) * 1000.0,
                    "issue_rpc_ok_ms": dt_ms,
                    "issue_rpc_fail_ms": float(getattr(self, "_grant_issue_fail_ms", 0.0)),
                    "issue_attempts": int(getattr(self, "_grant_issue_attempts", 1)),
                    "corpus_fetch_verify_ms": 0.0,
                    "complete_first_t0": 0.0,
                    "complete_rpc_ok_ms": 0.0,
                    "complete_rpc_fail_ms": 0.0,
                    "complete_rpc_unknown_commit_ms": 0.0,
                    "complete_backoff_ms": 0.0,
                    "complete_hb_ms": 0.0,
                    "complete_inter_step_wait_ms": 0.0,
                    "complete_last_return_t": 0.0,
                    "complete_attempts": 0,
                    "complete_unknown_commits": 0,
                    "complete_other_refusals": 0,
                }
                self._grant_issue_first_t0 = 0.0
                self._grant_issue_attempts = 0
                self._grant_issue_fail_ms = 0.0
                self._active_grants.append(gdoc)
            else:
                outcome = (False, reply.status, int(getattr(reply, "retry_after_ms", 0) or 0))
                self._grant_issue_fail_ms = float(getattr(self, "_grant_issue_fail_ms", 0.0)) + dt_ms
                self.telemetry.refusals_by_status[f"grant_issue:{reply.status.name}"] += 1
                if reply.status in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER) and len(self.endpoints.trunk_relays) > 1:
                    self._rotate_grant_channel()
        except DynError as exc:
            outcome = (False, exc.status, 0)
            self._grant_issue_fail_ms = float(getattr(self, "_grant_issue_fail_ms", 0.0)) + (time.monotonic() - t0) * 1000.0
            self.telemetry.refusals_by_status[f"grant_issue:{exc.status.name}"] += 1
            if exc.status in (D.UNKNOWN_COMMIT, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER) and len(self.endpoints.trunk_relays) > 1:
                self._rotate_grant_channel()
        except Exception as exc:
            self._grant_issue_fail_ms = float(getattr(self, "_grant_issue_fail_ms", 0.0)) + (time.monotonic() - t0) * 1000.0
            self.telemetry.refusals_by_status[f"grant_issue:{type(exc).__name__}"] += 1
        return outcome

    def _exercise_grants_and_corpus(self) -> None:
        """Real learner data loop:
          1. Issue a real DynGrant range (only when not already holding one).
          2. Fetch & cryptographically verify the EXACT assigned block(s) over pinned TLS.
          3. Complete each verified part via DynGrant.Complete (never completing unverified work).
        """
        if self._grant_transport is None or not self.behavior.enable_grants:
            return
        pid = self.telemetry.participant_id
        inc = self.telemetry.incarnation

        if not self._active_grants:
            self._issue_grant_once()

        # Do NOT fetch corpus blocks when no grant is held!
        if not self._active_grants:
            return

        # Corpus fidelity: crash abruptly while holding an active uncompleted grant
        if self.behavior.crash_mid_grant and not self._did_mid_grant_crash:
            self._did_mid_grant_crash = True
            self.telemetry.mid_grant_crashes += 1
            self.telemetry.crashed = True
            raise _MidGrantCrash("injected mid-grant crash")

        # Fetch + verify all assigned blocks of this grant, then complete every verified part.
        # NEVER abandon an open grant on transient Complete errors (UNKNOWN_COMMIT / REFUSED_DEADLINE /
        # RETRY_UNAVAILABLE / REFUSED_AUTH): leaving an uncompleted range open on the server pins
        # pidx['active_count'] == young_outstanding_ranges and causes permanent REFUSED_LEAD lockout.
        g = self._active_grants[0]
        done = self._verify_and_complete_grant(g)
        if done and self._active_grants and self._active_grants[0] is g:
            self._active_grants.popleft()

    def _grant_retry_tick(self) -> bool:
        """One Issue under the sealed retry rule, if the rule allows one now. True when granted."""
        pol = self._grant_policy
        if pol is None or self._grant_transport is None:
            self._grant_retry_due = None
            return False
        now = time.monotonic()
        if not pol.may_attempt(now):
            # Not due yet, or a cap is reached: asked again when due, or on a later step.
            self._grant_retry_due = pol.due if now < pol.due else None
            return False
        pol.note_attempt(now)
        ahead = not self._grant_work_due
        granted, status, hint_ms = self._issue_grant_once()
        tel = self.telemetry.grant_retry
        if granted:
            pol.note_success()
            self._grant_retry_due = None
            if ahead:
                tel["grant_prefetches"] = int(tel.get("grant_prefetches", 0)) + 1
            if not self._session_has_grant:
                self._session_has_grant = True
                firsts = tel.setdefault("session_first_grant_s", [])
                if len(firsts) < 64:
                    firsts.append(round(time.monotonic() - self._session_live_t0, 3))
        else:
            t_ref = time.monotonic()
            left = max(0.0, float(getattr(self, "_grant_window_end", 0.0)) - t_ref)
            wait = pol.note_refusal(t_ref, status, hint_ms, window_left_s=left) if status is not None else None
            self._grant_retry_due = pol.due if wait is not None else None
        tel.update(pol.counters())
        return granted

    def _grants_step_gated(self, cadence: bool, cadence_next: bool) -> None:
        """Grant work of one step under the sealed retry rule. At a cadence step (and at the first
        step of a session) work is due: use the grant in hand, or ask for one. One step before a
        cadence step a learner holding nothing asks ahead. It never asks right after completing a
        grant and never holds more than one. A refused request is asked again when the rule says,
        inside the step window (``_sleep_step``) or on a later step."""
        if self._grant_transport is None or not self.behavior.enable_grants:
            return
        from mesh.participant import grant_retry as _GR
        self._grant_policy.new_window()
        self._grant_window_end = time.monotonic() + max(0.0, float(self.behavior.step_time_s))
        if cadence:
            self._grant_work_due = True
        for _ in range(2):
            if self._active_grants:
                if not (self._grant_work_due or self._active_grants[0].get("_started")):
                    return  # asked ahead: work starts at the cadence step
                if self.behavior.crash_mid_grant and not self._did_mid_grant_crash:
                    self._did_mid_grant_crash = True
                    self.telemetry.mid_grant_crashes += 1
                    self.telemetry.crashed = True
                    raise _MidGrantCrash("injected mid-grant crash")
                g = self._active_grants[0]
                if not g.get("_started"):
                    g["_started"] = True
                    if isinstance(g.get("_trace"), dict):
                        g["_trace"]["work_start_t"] = time.monotonic()
                done = self._verify_and_complete_grant(g)
                if done and self._active_grants and self._active_grants[0] is g:
                    self._active_grants.popleft()
                    self._grant_work_due = False
                return  # nothing is asked right after (or while) completing
            if not (self._grant_work_due or _GR.ask_ahead(1 if cadence_next else 2, 0)):
                return
            if not self._grant_retry_tick() or not self._grant_work_due:
                return

    def _sleep_step(self, step_dt: float) -> bool:
        """The step's compute time. Under the sealed retry rule a refused grant request is asked
        again inside this window at the time the rule set; otherwise one plain sleep."""
        if self._grant_policy is None:
            return self._sleep(step_dt)
        end = time.monotonic() + step_dt
        self._grant_window_end = end
        while True:
            now = time.monotonic()
            due = self._grant_retry_due
            if due is None or due >= end or self._active_grants or self._grant_transport is None:
                return self._sleep(end - now)
            if self._sleep(due - now):
                return True
            self._grant_retry_tick()
            if self._grant_retry_due is not None and self._grant_retry_due <= time.monotonic():
                self._grant_retry_due = None  # no progress possible in this window

    def _maybe_heartbeat(self, *, force: bool = False) -> None:
        now_m = time.monotonic()
        hb_period = float(getattr(self, "_hb_period_s", 3.0))
        if force or (now_m - float(getattr(self, "_last_hb_ts", 0.0))) >= min(3.0, hb_period):
            self._send_heartbeat(progress=self.telemetry.steps + 1)
            self._last_hb_ts = time.monotonic()

    def _verify_and_complete_grant(self, grant_doc: dict[str, Any]) -> bool:
        """Fetch/verify assigned blocks and complete parts. Returns True when grant is finished
        (all parts completed or range no longer OUTSTANDING), False if transient retries remain."""
        if self._grant_transport is None:
            return True
        from mesh.control import txn as T

        rid = grant_doc.get("range_id")
        if rid is None:
            self.telemetry.refusals_by_status["grant_complete:missing_range_id"] += 1
            return True
        rng = grant_doc.get("range") if isinstance(grant_doc.get("range"), Mapping) else grant_doc
        vi = rng.get("visit_interval") if isinstance(rng, Mapping) else None
        if not isinstance(vi, Mapping):
            self.telemetry.refusals_by_status["grant_complete:missing_visit_interval"] += 1
            return True

        # Extract exact (part_idx, member, block_idx, part_tokens) from canon_range visit_interval
        parts_to_run: list[tuple[int, str, int, int]] = []
        if vi.get("kind") == "canon_range":
            member = str(vi["member"])
            b_indices = list(vi.get("block_indices") or ())
            p_tokens = list(vi.get("part_tokens") or ())
            for p_idx, (b_idx, p_tok) in enumerate(zip(b_indices, p_tokens)):
                parts_to_run.append((p_idx, member, int(b_idx), int(p_tok)))
        elif isinstance(vi.get("blocks"), list):
            for p_idx, blk in enumerate(vi["blocks"]):
                parts_to_run.append((
                    p_idx,
                    str(blk.get("member", "fwhq_sel")),
                    int(blk.get("block_idx", 0)),
                    int(blk.get("tokens", 32768)),
                ))
        if not parts_to_run:
            self.telemetry.refusals_by_status["grant_complete:empty_parts"] += 1
            return True

        verified_parts: set[int] = grant_doc.setdefault("_verified_parts", set())
        completed_parts: set[int] = grant_doc.setdefault("_completed_parts", set())
        trace = grant_doc.get("_trace")
        if isinstance(trace, dict) and float(trace.get("complete_last_return_t", 0.0)) > 0.0:
            trace["complete_inter_step_wait_ms"] += (time.monotonic() - float(trace["complete_last_return_t"])) * 1000.0
            trace["complete_last_return_t"] = 0.0
        all_ok = True
        if self._join_fanout and self.behavior.enable_corpus and self.endpoints.canon_urls:
            # Sealed wide_area.join_fanout: the grant's blocks are fetched and verified side by side (the
            # production stream fetches ahead on a pool: mesh/data/canon_stream.py); each part is still
            # completed only after ITS block was verified, one Complete after the other, below.
            todo = [(p_idx, member, b_idx) for p_idx, member, b_idx, _tok in parts_to_run
                    if p_idx not in completed_parts and p_idx not in verified_parts]
            if len(todo) > 1:
                t_corp = time.monotonic()
                gate = threading.Semaphore(max(1, int(self._join_fanout)))

                def _one(p_idx: int, member: str, b_idx: int) -> None:
                    with gate:
                        if self._fetch_and_verify_canon_block(member, b_idx):
                            verified_parts.add(p_idx)

                threads = [threading.Thread(target=_one, args=t, name="grant-blocks", daemon=True) for t in todo]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                if isinstance(trace, dict):
                    trace["corpus_fetch_verify_ms"] += (time.monotonic() - t_corp) * 1000.0
        for p_idx, member, b_idx, p_tok in parts_to_run:
            if p_idx in completed_parts:
                continue
            if self.stop_event.is_set():
                return False
            t_hb = time.monotonic()
            self._maybe_heartbeat()
            if isinstance(trace, dict):
                trace["complete_hb_ms"] += (time.monotonic() - t_hb) * 1000.0
            # 1. Fetch & cryptographically verify the exact block assigned by this grant (once per part)
            if p_idx not in verified_parts:
                if self.behavior.enable_corpus and self.endpoints.canon_urls:
                    t_corp = time.monotonic()
                    ok_corp = self._fetch_and_verify_canon_block(member, b_idx)
                    if isinstance(trace, dict):
                        trace["corpus_fetch_verify_ms"] += (time.monotonic() - t_corp) * 1000.0
                    if not ok_corp:
                        all_ok = False
                        break
                verified_parts.add(p_idx)
            # 2. Complete this verified part (retry transient refusals; keep grant queued if still pending)
            core = {"range_id": str(rid), "part": int(p_idx), "tokens": int(p_tok)}
            comp_body = {**core, "payload_hash": T.payload_hash(core)}
            part_ok = False
            range_gone = False
            for attempt in range(4):
                t_hb2 = time.monotonic()
                self._maybe_heartbeat()
                if isinstance(trace, dict):
                    trace["complete_hb_ms"] += (time.monotonic() - t_hb2) * 1000.0
                    if not trace["complete_first_t0"]:
                        trace["complete_first_t0"] = time.monotonic()
                    trace["complete_attempts"] += 1
                t_rpc = time.monotonic()
                try:
                    reply = self._grant_transport("Complete", comp_body)
                    rpc_ms = (time.monotonic() - t_rpc) * 1000.0
                    if reply.ok:
                        if isinstance(trace, dict):
                            trace["complete_rpc_ok_ms"] += rpc_ms
                        self._grant_transport.acknowledge("Complete", comp_body)
                        self.telemetry.grant_parts_completed += 1
                        completed_parts.add(p_idx)
                        part_ok = True
                        break
                    status_name = reply.status.name
                    self.telemetry.refusals_by_status[f"grant_complete:{status_name}"] += 1
                    if status_name == "REFUSED_DUPLICATE":
                        # Earlier UNKNOWN_COMMIT had already committed this part on the server.
                        if isinstance(trace, dict):
                            trace["complete_rpc_ok_ms"] += rpc_ms
                        self._grant_transport.acknowledge("Complete", comp_body)
                        self.telemetry.grant_parts_completed += 1
                        completed_parts.add(p_idx)
                        part_ok = True
                        break
                    if isinstance(trace, dict):
                        trace["complete_rpc_fail_ms"] += rpc_ms
                        if status_name == "UNKNOWN_COMMIT":
                            trace["complete_rpc_unknown_commit_ms"] += rpc_ms
                            trace["complete_unknown_commits"] += 1
                        else:
                            trace["complete_other_refusals"] += 1
                    if status_name == "REFUSED_STATE":
                        # Range is no longer OUTSTANDING (already completed or reclaimed).
                        self._grant_transport.acknowledge("Complete", comp_body)
                        range_gone = True
                        break
                    if status_name in ("REFUSED_AUTH", "RETRY_UNAVAILABLE", "RETRY_NOT_LEADER", "UNKNOWN_COMMIT", "REFUSED_DEADLINE"):
                        t_bk = time.monotonic()
                        if status_name == "REFUSED_AUTH":
                            self._maybe_heartbeat(force=True)
                        elif status_name == "RETRY_NOT_LEADER":
                            self._rotate_grant_channel()
                        stopped = self._sleep(self._complete_backoff_s(attempt))
                        if isinstance(trace, dict):
                            trace["complete_backoff_ms"] += (time.monotonic() - t_bk) * 1000.0
                        if stopped:
                            return False
                        continue
                    break
                except DynError as exc:
                    rpc_ms = (time.monotonic() - t_rpc) * 1000.0
                    status_name = exc.status.name
                    self.telemetry.refusals_by_status[f"grant_complete:{status_name}"] += 1
                    if status_name == "REFUSED_DUPLICATE":
                        if isinstance(trace, dict):
                            trace["complete_rpc_ok_ms"] += rpc_ms
                        self._grant_transport.acknowledge("Complete", comp_body)
                        self.telemetry.grant_parts_completed += 1
                        completed_parts.add(p_idx)
                        part_ok = True
                        break
                    if isinstance(trace, dict):
                        trace["complete_rpc_fail_ms"] += rpc_ms
                        if status_name == "UNKNOWN_COMMIT":
                            trace["complete_rpc_unknown_commit_ms"] += rpc_ms
                            trace["complete_unknown_commits"] += 1
                        else:
                            trace["complete_other_refusals"] += 1
                    if status_name == "REFUSED_STATE":
                        self._grant_transport.acknowledge("Complete", comp_body)
                        range_gone = True
                        break
                    if status_name in ("UNKNOWN_COMMIT", "RETRY_UNAVAILABLE", "RETRY_NOT_LEADER", "REFUSED_AUTH", "REFUSED_DEADLINE"):
                        t_bk = time.monotonic()
                        if status_name == "REFUSED_AUTH":
                            self._maybe_heartbeat(force=True)
                        elif status_name == "RETRY_NOT_LEADER":
                            self._rotate_grant_channel()
                        elif (status_name == "UNKNOWN_COMMIT" and "UNAVAILABLE" in str(exc)
                              and self._grant_policy is not None and len(self.endpoints.trunk_relays) > 1):
                            # Sealed grant runtime block only (as the retry rule itself). The relay gave NO
                            # answer (it is down or restarting): ask the next relay, as a refused Issue already
                            # does. A part the dead relay did commit answers REFUSED_DUPLICATE there, which
                            # counts as completed above. Before this a learner whose own relay was killed asked
                            # that relay alone until it was back.
                            self._rotate_grant_channel()
                        stopped = self._sleep(self._complete_backoff_s(attempt))
                        if isinstance(trace, dict):
                            trace["complete_backoff_ms"] += (time.monotonic() - t_bk) * 1000.0
                        if stopped:
                            return False
                        continue
                    break
                except Exception as exc:
                    self.telemetry.refusals_by_status[f"grant_complete:{type(exc).__name__}"] += 1
                    self.telemetry.errors.append(f"grant_complete: {type(exc).__name__}: {exc}")
                    break
            if range_gone:
                # Server already closed or reclaimed this range; drop from active queue so Issue can proceed.
                if len(completed_parts) == len(parts_to_run):
                    self.telemetry.grants_completed += 1
                    self._note_grant_completed(rid, parts_to_run, vi)
                    now_done = time.monotonic()
                    self.telemetry.grant_completion_times_s.append(now_done - self._worker_t0)
                    self._record_grant_trace(rid, len(parts_to_run), trace, now_done)
                return True
            if not part_ok:
                all_ok = False
                break
        if all_ok and len(completed_parts) == len(parts_to_run):
            self.telemetry.grants_completed += 1
            self._note_grant_completed(rid, parts_to_run, vi)
            now_done = time.monotonic()
            self.telemetry.grant_completion_times_s.append(now_done - self._worker_t0)
            self._record_grant_trace(rid, len(parts_to_run), trace, now_done)
            return True
        if isinstance(trace, dict):
            trace["complete_last_return_t"] = time.monotonic()
        return False

    def _complete_backoff_s(self, attempt: int) -> float:
        """Wait after the (attempt + 1)-th transient refusal of a Complete: the sealed grant retry rule's
        backoff, or 0.25 s per attempt as before when the rule is not sealed."""
        if self._grant_policy is None:
            return 0.25 * (attempt + 1)
        from mesh.participant import grant_retry as _GR
        return _GR.complete_retry_delay(self._grant_complete_rng, attempt + 1)

    def _note_grant_completed(self, range_id: Any, parts_to_run: Sequence[tuple[int, str, int, int]], interval: Any) -> None:
        """Every part of this grant was acknowledged by the data authority: it may now be cited."""
        led = getattr(self, "_citations", None)
        if led is None:
            return
        led.note_completed(
            str(range_id),
            sum(int(p[3]) for p in parts_to_run),
            interval=interval if isinstance(interval, Mapping) else None,
        )

    def _offer_grant_fields(self, fid: int, *, handle: str, tokens: int, steps: int) -> dict[str, Any] | None:
        """Grant citation for one offer: ``{}`` when the sealed block does not ask for it, ``None``
        when it does and this learner has no completed grant left to cite on the fragment (an
        honest learner then has nothing trained to offer), else ``grant_ids`` with the clamped
        ``c_tokens`` and ``c_steps``. Same client code as the real learner (`mesh.guards.grant_citation`).
        """
        led = getattr(self, "_citations", None)
        if led is None:
            return {}
        from mesh.guards.grant_citation import cited_envelope_fields
        fields = cited_envelope_fields(led, fid, offer_id=handle, claimed_tokens=tokens, claimed_steps=steps)
        return fields or None

    def _offer_outcome(self, handle: str, outcome: str) -> None:
        """``outcome``: "sent" (taken, or unknown after the bytes left) or "refused" (the home said no)."""
        led = getattr(self, "_citations", None)
        if led is None:
            return
        if outcome == "refused":
            led.release(handle)
        else:
            led.confirm(handle)

    def _record_grant_trace(self, range_id: Any, n_parts: int, trace: Any, done_t: float) -> None:
        if not isinstance(trace, dict):
            return
        first_t0 = float(trace.get("first_issue_t0") or done_t)
        comp_t0 = float(trace.get("complete_first_t0") or done_t)
        e2e_ms = (done_t - first_t0) * 1000.0
        work_t0 = float(trace.get("work_start_t") or 0.0)
        hold_ms = None
        if work_t0 > 0.0:
            # A grant asked for ahead of need waited in reserve: report that wait apart from the round trip.
            hold_ms = max(0.0, (work_t0 - float(trace.get("issue_ok_t") or work_t0)) * 1000.0)
            e2e_ms = max(0.0, e2e_ms - hold_ms)
        rec = {
            "range_id": str(range_id),
            "parts": int(n_parts),
            "completed_at_s": round(done_t - self._worker_t0, 3),
            "e2e_ms": round(e2e_ms, 2),
            "issue_wall_ms": round(float(trace.get("issue_wall_ms", 0.0)), 2),
            "issue_rpc_ok_ms": round(float(trace.get("issue_rpc_ok_ms", 0.0)), 2),
            "issue_rpc_fail_ms": round(float(trace.get("issue_rpc_fail_ms", 0.0)), 2),
            "issue_attempts": int(trace.get("issue_attempts", 1)),
            "corpus_fetch_verify_ms": round(float(trace.get("corpus_fetch_verify_ms", 0.0)), 2),
            "complete_wall_ms": round((done_t - comp_t0) * 1000.0, 2),
            "complete_rpc_ok_ms": round(float(trace.get("complete_rpc_ok_ms", 0.0)), 2),
            "complete_rpc_fail_ms": round(float(trace.get("complete_rpc_fail_ms", 0.0)), 2),
            "complete_rpc_unknown_commit_ms": round(float(trace.get("complete_rpc_unknown_commit_ms", 0.0)), 2),
            "complete_backoff_ms": round(float(trace.get("complete_backoff_ms", 0.0)), 2),
            "complete_hb_ms": round(float(trace.get("complete_hb_ms", 0.0)), 2),
            "complete_inter_step_wait_ms": round(float(trace.get("complete_inter_step_wait_ms", 0.0)), 2),
            "complete_attempts": int(trace.get("complete_attempts", 0)),
            "complete_unknown_commits": int(trace.get("complete_unknown_commits", 0)),
            "complete_other_refusals": int(trace.get("complete_other_refusals", 0)),
        }
        if hold_ms is not None:
            rec["reserve_hold_ms"] = round(hold_ms, 2)
        self.telemetry.grant_traces.append(rec)
        if len(self.telemetry.grant_traces) > 128:
            self.telemetry.grant_traces = self.telemetry.grant_traces[-128:]

    def _build_offer(self, **kwargs: Any):
        """One offer from the shared synthetic payload builder (an adversary client overrides this)."""
        if not kwargs.get("grant_ids"):
            kwargs.pop("grant_ids", None)
        if not kwargs.get("content_key"):
            kwargs.pop("content_key", None)
        if "objective_bias" not in kwargs:
            from mesh.guards.loss_probe_service import synthetic_objective_bias
            bias = synthetic_objective_bias(self._run_object)
            if bias:
                kwargs["objective_bias"] = bias
        elif not kwargs["objective_bias"]:
            kwargs.pop("objective_bias")
        if getattr(self, "_offer_canonical", False):
            kwargs["canonical"] = True          # sealed offer_coding: frames with ascending positions
        if "state_root" not in kwargs and SyntheticLearner._commits_state(self):
            # sealed spot_state_commitment. The simulator's learner has no optimizer and no weights: its
            # "state" is what its update is a function of. A stand-in that exercises the field, not a state.
            from mesh.guards.spot_commit import state_root
            kwargs["state_root"] = state_root({
                "stand_in": "the simulator's learner holds no state", "content_key": str(kwargs.get("content_key") or ""),
                "version": str(int(kwargs["version"])), "step": str(int(kwargs["step"])), "fragment": str(int(kwargs["layout"].fragment_id)),
                "previous_root": str(getattr(self, "_prev_state_root", {}).get(int(kwargs["layout"].fragment_id), ""))})
            self.__dict__.setdefault("_prev_state_root", {})[int(kwargs["layout"].fragment_id)] = kwargs["state_root"]
        return build_trunk_offer(**kwargs)

    @staticmethod
    def _commits_state(self) -> bool:
        """Is spot_state_commitment sealed for this learner's run? (Takes the learner as an argument: callers
        reach the offer builder with stand-in objects that have none of this class's methods.)"""
        flag = self.__dict__.get("_spot_state_commitment")
        if flag is None:
            from mesh.control.update_guards import UpdateGuardsPolicy
            ro = getattr(self, "_run_object", None)
            if not ro:
                return False                   # not admitted yet: nothing is known, nothing is cached
            pol = UpdateGuardsPolicy.from_run_object(ro)
            flag = self.__dict__["_spot_state_commitment"] = bool(pol is not None and pol.spot_state_commitment)
        return bool(flag)

    def _window_content_key(self, grant_ids: tuple[str, ...], version: int, steps: int | None = None) -> str | None:
        """Duplicate assignment sealed (one grant per offer): the synthetic update is a function
        of the granted block window and the base version, as a real update is of its data and base.
        Spot validation sealed: also of the inner steps made (`steps`; None without that key)."""
        from mesh.guards.grant_citation import offer_content_key
        return offer_content_key(getattr(self, "_citations", None), grant_ids, int(version), int(steps or 0))

    def _submit_trunk_offer(self, fid: int, *, step: int) -> None:
        if self._trunk_transport is None:
            return
        if self._net_impair():
            return
        lay = self.layouts[fid]
        self._poll_single_fragment(fid)
        cur_v = self._frag_version[fid]
        cur_dig = self._frag_digest[fid]
        cur_term = self._frag_term[fid]

        fault = "none"
        if self.behavior.fault_mode != "none":
            if self.behavior.fault_every_n_offers <= 1 or (self.telemetry.offers_sent % self.behavior.fault_every_n_offers == 0):
                fault = self.behavior.fault_mode

        if not hasattr(self, "_last_sent_version"):
            self._last_sent_version: dict[int, int] = {}
        if fault == "none" and self._last_sent_version.get(fid) == cur_v:
            return
        if fault == "none" and getattr(self, "_coverage_spread_on", False):
            # The turn was decided for the version held a moment ago; the read just above may have
            # moved it. The class of a round follows from its version, so the learner looks again:
            # an offer for a round it is not in would be uploaded only to be refused not_scheduled.
            plan = self._frag_cov.get(fid)
            if plan is None or (int(plan[0]) > 1 and (
                    plan[2] is None or not _COV.scheduled(plan[2], int(fid), int(cur_v),
                                                          int(self.telemetry.node_id), int(plan[0])))):
                self.telemetry.refusals_by_status["trunk_send:turn_passed"] += 1
                return
        if self._install_on_turn and not self._install_for_turn(fid, cur_v):
            # No base at this version: nothing valid to offer. The turn is not spent: the round may
            # be waiting for exactly this learner, so it tries again, not sooner than in two seconds.
            if int(self._frag_offered_v.get(fid, -1)) >= cur_v:
                self._frag_offered_v[fid] = cur_v - 1
            self._install_retry_at[fid] = time.monotonic() + 2.0
            return
        if self._install_on_turn and self.telemetry.install_seconds > getattr(self, "_install_seconds_seen", 0.0):
            # bytes were just fetched for this turn: if the round closed meanwhile, an offer on its
            # base would be uploaded only to be refused as stale. One head read (no model bytes).
            self._install_seconds_seen = self.telemetry.install_seconds
            try:
                head_now = self._trunk_transport.head_info(fid)
                moved = bool(head_now.get("known")) and int(head_now.get("version", 0)) > cur_v
            except Exception:  # noqa: BLE001 - when the head cannot be read the offer is sent as before
                moved = False
            if moved:
                self.telemetry.refusals_by_status["trunk_install:version_moved"] += 1
                return

        win_steps = int(self.behavior.steps_per_round)
        win_tokens = int(self.behavior.steps_per_round * self.behavior.tokens_per_step)
        cite_handle = f"f{fid}-s{step}-v{cur_v}"
        grant_fields = self._offer_grant_fields(fid, handle=cite_handle, tokens=win_tokens, steps=win_steps) if fault == "none" else {}
        if grant_fields is None:
            self.telemetry.refusals_by_status["trunk_offer:no_completed_grant_to_cite"] += 1
            return
        if grant_fields:
            win_tokens, win_steps = int(grant_fields["c_tokens"]), int(grant_fields["c_steps"])
        built = self._build_offer(
            seed=self.endpoints.seed,
            participant_id=self.telemetry.participant_id,
            node_id=self.telemetry.node_id,
            incarnation=self.telemetry.incarnation,
            step=step,
            layout=lay,
            run_epoch=self.endpoints.run_epoch,
            term=cur_term,
            version=cur_v,
            base_digest=cur_dig,
            steps_in_window=win_steps,
            tokens_in_window=win_tokens,
            grant_ids=tuple(grant_fields.get("grant_ids", ())),
            content_key=self._window_content_key(tuple(grant_fields.get("grant_ids", ())), cur_v, win_steps),
            density=self._sealed_density,
            debt_density_ratio=0.0 if lay.is_router_fragment else self._sealed_debt_ratio,
            step_s=max(0.01, self.behavior.step_time_s),
            fault_mode=fault if fault != "bad_auth" else "none",
            density_epoch=0 if self._sealed_density_policy else -1,
            nominal_tokens_per_step=self.behavior.tokens_per_step if self._sealed_declare_nominal else 0,
            nominal_sequence=1 if self._sealed_declare_nominal else 0,
            is_owner=False,
        )
        self.telemetry.offers_sent += 1
        if fault != "none":
            self.telemetry.fault_offers_sent += 1
        self.telemetry.submissions.append(built.metadata)
        self.telemetry.bytes_sent += built.total_bytes

        t0 = time.monotonic()
        # Optional bad_auth fault: temporarily swap auth token to bogus bytes
        orig_auth = self._trunk_transport._auth
        try:
            if fault == "bad_auth":
                self._trunk_transport._auth = None
            self._trunk_transport.send(built.envelope, built.packets)
            self.telemetry.offer_bytes_on_wire = int(getattr(self._trunk_transport, "offer_bytes_on_wire", 0))
            if fault == "none":
                self._last_sent_version[fid] = cur_v
            dt_ms = (time.monotonic() - t0) * 1000.0
            self.telemetry.submit_latencies_ms.append(dt_ms)
            if len(self.telemetry.submit_latencies_ms) > 256:
                self.telemetry.submit_latencies_ms = self.telemetry.submit_latencies_ms[-256:]
            self.telemetry.offers_accepted_rpc += 1
            self._offer_outcome(cite_handle, "sent")
        except TrunkSendRefused as exc:
            self._offer_outcome(cite_handle, "refused")
            self.telemetry.offers_refused += 1
            if fault != "none":
                self.telemetry.fault_offers_refused += 1
            self.telemetry.refusals_by_status[f"trunk_send:{exc.reason}"] += 1
            if exc.reason == "stale_term" and getattr(self, "_seat_directory", None) is not None:
                # Sealed relay_ids: the seat was taken over and its home holds a lease at a higher term.
                # No record carries that term until the first round under it closes, and that round
                # waits for offers built for it: read the term from the home's head now (the native
                # learner does the same from its head poll) instead of waiting for the round deadline.
                try:
                    head_term = int(self._trunk_transport.home_term(fid))
                    if head_term > self._frag_term[fid]:
                        self._frag_term[fid] = head_term
                        self.telemetry.refusals_by_status["trunk_send:stale_term_adopted_head_term"] += 1
                except Exception:  # noqa: BLE001 - the next refusal asks again
                    pass
            if exc.reason in ("stale_version", "stale_term"):
                self._poll_single_fragment(fid)
        except (TrunkTransportError, grpc.RpcError) as exc:
            self._offer_outcome(cite_handle, "sent")  # outcome unknown: never cite these grants again
            self.telemetry.offers_refused += 1
            if fault != "none":
                self.telemetry.fault_offers_refused += 1
            code_name = exc.code().name if hasattr(exc, "code") and callable(exc.code) else type(exc).__name__
            self.telemetry.refusals_by_status[f"trunk_rpc:{code_name}"] += 1
        finally:
            self._trunk_transport._auth = orig_auth
            # Discard payload bytes immediately for bounded memory!
            del built

    def _coverage_due(self, frag_ids: Sequence[int], step: int) -> list[int]:
        """Fragments to offer to on this step under the sealed schedule: the
        rounds this identity is scheduled for and has not offered to yet, at
        most ``COVERAGE_MAX_OFFERS_PER_STEP``, taken round-robin from a cursor
        that starts at an identity-derived fragment (``_coverage_mark_offered``
        moves it past each fragment actually offered to). A learner that
        cannot keep up with its turns therefore still serves every fragment
        equally, and no two learners walk the fragments in step with each other."""
        node_id = int(self.telemetry.node_id)
        seed = int(self.endpoints.run_epoch)
        n = len(frag_ids)
        if n == 0:
            return []
        if self._cov_cursor is None:
            self._cov_cursor = _COV.identity_phase(seed, node_id, n)
        due: list[int] = []
        for k in range(n):
            fid = frag_ids[(self._cov_cursor + k) % n]
            version = int(self._frag_version[fid])
            if self._frag_offered_v[fid] >= version:
                continue
            if getattr(self, "_install_retry_at", None) and time.monotonic() < self._install_retry_at.get(fid, 0.0):
                continue
            plan = self._frag_cov[fid]
            if plan is None:
                continue
            strata, _start, salt = plan
            if int(strata) > 1 and (salt is None or not _COV.scheduled(salt, int(fid), version, node_id, int(strata))):
                continue
            due.append(fid)
            if len(due) >= COVERAGE_MAX_OFFERS_PER_STEP:
                break
        return due

    def _coverage_mark_offered(self, frag_ids: Sequence[int], fid: int) -> None:
        self._frag_offered_v[fid] = int(self._frag_version[fid])
        self._cov_cursor = (list(frag_ids).index(fid) + 1) % max(1, len(frag_ids))

    def _greedy_reads(self, fid: int) -> None:
        """Behaviour ``greedy_reads``: download every blob the relay holds of this fragment again and
        install nothing of it."""
        for _ in range(int(getattr(self.behavior, "greedy_reads", 0) or 0)):
            try:
                items = self._trunk_transport.poll_records(fid, 0)
                self.telemetry.greedy_read_bytes += sum(len(b) for _r, b in items if b)
            except Exception as exc:  # noqa: BLE001
                self.telemetry.greedy_reads_refused += 1
                self.telemetry.refusals_by_status[f"greedy_read:{type(exc).__name__}"] += 1

    def _poll_single_fragment(self, fid: int, *, catchup: bool = False) -> None:
        if self._trunk_transport is None:
            return
        if int(getattr(getattr(self, "behavior", None), "greedy_reads", 0) or 0) > 0:
            self._greedy_reads(fid)
        try:
            if catchup:
                head = self._trunk_transport.head_info(fid)
                if head.get("known") and int(head.get("version", 0)) > self._frag_version[fid]:
                    self._frag_version[fid] = int(head["version"])
                    self._frag_cov[fid] = None          # head only: this version's record was not seen
                    if head.get("digest"):
                        self._frag_digest[fid] = str(head["digest"])
                    if head.get("term"):
                        self._frag_term[fid] = int(head["term"])
                    self.telemetry.fragment_versions[fid] = self._frag_version[fid]
                    # A learner that joins after a version was published still needs that version's
                    # plan: if it waited for the NEXT record and the open round is waiting for it,
                    # neither would ever move (a whole fleet joining within one round did exactly that).
                    self._read_coverage_plan(fid)
                    return
            since = self._frag_version[fid]
            if self._install_on_turn:
                self._follow_records(fid, since)
                return
            _t_poll = time.monotonic()
            _swarm_node = getattr(self, "_swarm", None)          # sealed trunk_swarm only
            if _swarm_node is None:
                _swarm_node = getattr(self, "_dist", None)       # sealed dist_mirrors only
            if _swarm_node is not None and _swarm_node is getattr(self, "_dist", None):
                items = self._poll_records_dist(fid, since)
            elif _swarm_node is not None:
                items = self._poll_records_swarm(fid, since)
            else:
                items = self._trunk_transport.poll_records(fid, since)
            if not items:
                return
            if _swarm_node is None:
                _n_blobs = sum(1 for rec, blob in items if rec.kind == KIND_UPDATE and blob)
                if _n_blobs:
                    self.telemetry.blob_fetches += _n_blobs
                    if len(self.telemetry.blob_fetch_s) < 2048:
                        self.telemetry.blob_fetch_s.append((time.monotonic() - _t_poll) / _n_blobs)
            proofs = getattr(self._trunk_transport, "last_record_proofs", None) or {}
            max_v = max(int(rec.version) for rec, _ in items)
            lag = max_v - since
            if lag > 0:
                self.telemetry.install_lags.append(lag)
                if len(self.telemetry.install_lags) > 256:
                    self.telemetry.install_lags = self.telemetry.install_lags[-256:]
            for rec, blob in items:
                v = int(rec.version)
                if v <= self._frag_version[fid]:
                    continue
                if rec.kind == KIND_UPDATE and blob:
                    self.telemetry.bytes_received += len(blob)
                    if rec.blob_cid and cid_of(blob) != rec.blob_cid:
                        self.telemetry.errors.append(f"blob_cid mismatch f={fid} v={v}")
                        continue
                    if bytes(blob[:4]) == b"MTZB" and not self._verify_compressed_blob(fid, v, rec, blob):
                        continue
                self._frag_version[fid] = v
                self._frag_cov[fid] = self._coverage_plan_of(fid, rec)
                self._frag_digest[fid] = str(rec.digest)
                self._frag_term[fid] = max(self._frag_term[fid], int(rec.term))
                self.telemetry.fragment_versions[fid] = v
                self.telemetry.installs += 1
                if (fid, v) not in self._seen_receipt_keys and len(self.telemetry.signed_receipts) < 64:
                    self._seen_receipt_keys.add((fid, v))
                    from mesh.runtime.trunk_syncer.wire import ACCEPTED as _ACC
                    self.telemetry.signed_receipts.append({
                        "fragment_id": fid,
                        "version": v,
                        "prev_digest": str(rec.prev_digest),
                        "digest": str(rec.digest),
                        "blob_cid": str(rec.blob_cid),
                        "kind": str(rec.kind),
                        "proof": proofs.get(f"{fid}:{v}"),
                        "accepted_offer_ids": [str(c.offer_id) for c in rec.contributors if c.disposition == _ACC],
                    })
                jrec = {
                    "participant_id": self.telemetry.participant_id,
                    "node_id": self.telemetry.node_id,
                    "incarnation": self.telemetry.incarnation,
                    "step": self.telemetry.steps,
                    "fragment_id": fid,
                    "version": v,
                    "digest": str(rec.digest),
                    "kind": str(rec.kind),
                    "ts_ns": time.time_ns(),
                }
                self.telemetry.install_journal.append(jrec)
                with self._journal_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(jrec, sort_keys=True) + "\n")
                # Discard blob bytes immediately!
                del blob
        except Exception as exc:
            self.telemetry.refusals_by_status[f"trunk_poll:{type(exc).__name__}"] += 1

    def _verify_compressed_blob(self, fid: int, v: int, rec: Any, blob: bytes) -> bool:
        """A version published through zstd (sealed publication_zstd_level): unwrap it under the bound
        of this fragment's size and require the blob inside to be the one the signed record names.
        This learner holds no parameters, so this is its whole install check; a real learner applies
        the blob inside and compares the digest of the resulting state (``trunk_syncer/learner.py``)."""
        from mesh.runtime.trunk_syncer import zblob as _zb

        tel = self.telemetry
        t0 = time.monotonic()
        try:
            inner = _zb.unwrap(blob, numel=int(sum(int(n) for n in self.layouts[fid].numels)))
            want = _zb.inner_cid_of_stats(rec.stats)
            ok = want is not None and cid_of(inner) == want
        except ValueError as exc:
            ok = False
            inner = b""
            tel.errors.append(f"compressed blob refused f={fid} v={v}: {exc}")
        tel.z_unwrap_seconds += time.monotonic() - t0
        if not ok:
            tel.z_blobs_refused += 1
            if inner:
                tel.errors.append(f"compressed blob content mismatch f={fid} v={v}")
            return False
        tel.z_blobs_verified += 1
        tel.z_bytes_wire += len(blob)
        tel.z_bytes_inner += len(inner)
        return True

    def _start_swarm(self, sealed: Any) -> None:
        """Sealed ``legacy_trunk_home.trunk_swarm`` (TRUNK_SWARM.md): start this learner's node. Without
        the key, or without a seed address, nothing is started and every blob comes from the relay RPC."""
        if self._swarm is not None or not sealed or not self.endpoints.swarm_seeds:
            return
        from mesh.runtime.trunk_syncer import swarm as _swarm

        cfg = _swarm.config_from_sealed(sealed)
        fault = str(getattr(self.behavior, "swarm_fault", "none") or "none")
        ident_kw: dict[str, Any] = {}
        if cfg.auth:
            # sealed auth: the node signs with this learner's own node key, the one its offers are signed with
            auth = self._trunk_auth
            ident_kw["identity"] = _swarm.SwarmIdentity(
                run_id=str(auth.run_id), seed=bytes(auth.seed), participant_id=str(auth.participant_id),
                incarnation=int(auth.participant_incarnation or self.telemetry.incarnation))
        if fault != "none":
            from mesh.participant.backends.synthetic.swarm_faults import hostile_class

            node = hostile_class(cfg)(int(self.telemetry.node_id), cfg, list(self.endpoints.swarm_seeds), fault=fault, **ident_kw)
        else:
            node = _swarm.node_class(cfg)(int(self.telemetry.node_id), cfg, list(self.endpoints.swarm_seeds), **ident_kw)
        node.start()
        self._swarm = node

    def _start_dist(self, sealed: Any) -> None:
        """Sealed ``legacy_trunk_home.dist_mirrors`` (DIST_TIER.md): this learner's fetcher. It opens
        outbound HTTP connections to the operator's mirrors and nothing else. Without the key, or without
        an address to read the mirror list from, nothing is made and every blob comes from the relay RPC."""
        if self._dist is not None or not sealed or not self.endpoints.dist_bootstrap:
            return
        from mesh.runtime.trunk_syncer import dist as _dist

        auth = self._trunk_auth
        incarnation = int(auth.participant_incarnation or self.telemetry.incarnation)
        kw: dict[str, Any] = {"identity": {"seed": bytes(auth.seed), "participant_id": str(auth.participant_id), "incarnation": incarnation},
                              "trusted_only": bool(getattr(self.behavior, "dist_trusted_only", False))}
        if bool(getattr(self.behavior, "dist_serve", False)) and int((sealed or {}).get("volunteers", 0) or 0) == 1 \
                and self.endpoints.dist_registrar:
            kw.update(self._start_dist_serve(str(auth.run_id), bytes(auth.seed), incarnation))
        self._dist = _dist.learner_fetcher(sealed, run_id=str(auth.run_id), node_id=int(self.telemetry.node_id),
                                           bootstrap=list(self.endpoints.dist_bootstrap), **kw)

    def _start_dist_serve(self, run_id: str, seed: bytes, incarnation: int) -> dict:
        """This learner opted in to serve (DIST_TIER.md section 5a): ONE more process beside it, which listens;
        this process still does not. The fetcher writes verified blobs where that process reads them."""
        import socket as _socket
        import subprocess as _subprocess
        import sys as _sys

        proc = getattr(self, "_dist_serve_proc", None)
        blob_dir = self.volume / "served_blobs"
        if proc is not None and proc.poll() is None:
            return {"store_dir": blob_dir, "own_url": self._dist_serve_url}
        blob_dir.mkdir(parents=True, exist_ok=True)
        key_file = self.volume / "serve_cert_node.key"
        fd = os.open(str(key_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(seed)
        with _socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = int(probe.getsockname()[1])
        url = f"http://127.0.0.1:{port}"
        fault = str(getattr(self.behavior, "dist_serve_fault", "none") or "none")
        module = "mesh.participant.backends.synthetic.dist_faults" if fault in ("garbage", "stall") else "mesh.runtime.trunk_syncer.dist_serve"
        cmd = [_sys.executable, "-u", "-m", module, "volunteer", "--run-id", run_id, "--node-key-file", str(key_file),
               "--incarnation", str(incarnation), "--directory", str(blob_dir), "--bind", f"127.0.0.1:{port}", "--public-url", url,
               "--registrar", str(self.endpoints.dist_registrar), "--announce-s", "10", "--with-parent",
               "--status-out", str(self.volume / "serve_status.json")]
        if self.endpoints.dist_serve_pid_dir:
            Path(self.endpoints.dist_serve_pid_dir).mkdir(parents=True, exist_ok=True)
            cmd += ["--pid-file", str(Path(self.endpoints.dist_serve_pid_dir) / f"{int(self.telemetry.node_id)}.pid")]
        if fault in ("garbage", "stall"):
            cmd += ["--fault", fault, "--fault-after-s", str(float(self.behavior.dist_serve_fault_after_s))]
        elif fault == "liar":
            cmd += ["--claimed-kbps", "10000000", "--max-kbps", "64"]
        self._dist_serve_proc = _subprocess.Popen(cmd, stdout=open(self.volume / "serve.log", "wb"), stderr=_subprocess.STDOUT)
        self._dist_serve_url = url
        self.telemetry.dist_serve_url = url
        return {"store_dir": blob_dir, "own_url": url}

    def _poll_records_dist(self, fid: int, since: int) -> list[tuple[Any, bytes | None]]:
        """The records above ``since`` from the relay WITHOUT their blobs, each UPDATE's blob then fetched by
        the content id its home-signed record names: from the mirrors the record says hold it, the other
        mirrors of the list, and the relay RPC when no mirror delivers. Stops at the first version whose
        blob cannot be had, exactly as the relay's own page does."""
        tel = self.telemetry
        recs = self._trunk_transport.poll_records(fid, since, include_blobs=False)
        out: list[tuple[Any, bytes | None]] = []
        for rec, _none in recs:
            v = int(rec.version)
            if rec.kind != KIND_UPDATE or not rec.blob_cid:
                out.append((rec, None))
                continue
            t0 = time.monotonic()
            res = self._dist.fetch(str(rec.blob_cid), rec.stats)
            tel.dist_fetches += 1
            tel.dist_bytes_wasted += res.bytes_wasted
            tel.bytes_received += res.bytes_wasted       # the base accounting below adds len(blob)
            blob = res.blob
            if blob is None:
                tel.dist_fetch_failed += 1
                tel.refusals_by_status[f"dist:{res.why or 'failed'}"] += 1
                page = self._trunk_transport.poll_records(fid, v - 1, max_records=1, include_blobs=True)
                blob = next((b for r, b in page if int(r.version) == v and b), None)
                if blob is None:
                    break
                tel.dist_bytes_relay += len(blob)
            else:
                tel.dist_bytes_mirror += len(blob)
            tel.blob_fetches += 1
            if len(tel.blob_fetch_s) < 2048:
                tel.blob_fetch_s.append(time.monotonic() - t0)
            out.append((rec, blob))
        from mesh.runtime.trunk_syncer import dist as _dist

        tel.dist_stats = _dist.merge_snapshots(getattr(self, "_dist_earlier", None), self._dist.snapshot())
        return out

    def _poll_records_swarm(self, fid: int, since: int) -> list[tuple[Any, bytes | None]]:
        """The records above ``since`` from the relay WITHOUT their blobs, each UPDATE's blob then fetched by
        the content id its home-signed record names: from other learners first, the seed for the rest, the
        relay RPC when the swarm gives nothing. Stops at the first version whose blob cannot be had, exactly
        as the relay's own page does."""
        tel = self.telemetry
        recs = self._trunk_transport.poll_records(fid, since, include_blobs=False)
        out: list[tuple[Any, bytes | None]] = []
        for rec, _none in recs:
            v = int(rec.version)
            if rec.kind != KIND_UPDATE or not rec.blob_cid:
                out.append((rec, None))
                continue
            t0 = time.monotonic()
            res = self._swarm.fetch(str(rec.blob_cid))
            tel.swarm_fetches += 1
            tel.swarm_bytes_peer += res.bytes_peer
            tel.swarm_bytes_seed += res.bytes_seed
            tel.swarm_bytes_seed_forced += res.bytes_seed_forced
            tel.swarm_bytes_wasted += res.bytes_wasted
            tel.swarm_banned_garbage += res.banned_garbage
            tel.swarm_banned_stall += res.banned_stall
            tel.swarm_deadline_fetches += 1 if res.used_deadline else 0
            blob = res.blob
            if blob is None:
                # the swarm gave nothing (no seed reachable, or the seed does not hold it yet): the relay RPC
                tel.swarm_fetch_failed += 1
                tel.refusals_by_status[f"swarm:{res.why or 'failed'}"] += 1
                tel.bytes_received += res.bytes_peer + res.bytes_seed + res.bytes_seed_forced + res.bytes_wasted
                page = self._trunk_transport.poll_records(fid, v - 1, max_records=1, include_blobs=True)
                blob = next((b for r, b in page if int(r.version) == v and b), None)
                if blob is None:
                    break
                tel.swarm_bytes_relay += len(blob)
                self._swarm.adopt(str(rec.blob_cid), blob)      # wire 2: held and announced once its signed list is had
            else:
                # the base accounting below adds len(blob): the rest is what the swarm cost beyond it
                tel.bytes_received += res.bytes_wasted
            tel.blob_fetches += 1
            if len(tel.blob_fetch_s) < 2048:
                tel.blob_fetch_s.append(time.monotonic() - t0)
            out.append((rec, blob))
        tel.swarm_bytes_served = int(self._swarm.counters.get("bytes_served", 0))
        tel.swarm_node_counters = {k: int(v) for k, v in list(self._swarm.counters.items())}
        tel.swarm_node_stats = self._swarm.stats.snapshot()
        tel.swarm_ban_events = [[int(p), str(w)] for p, w in list(self._swarm.ban_events)]
        return out

    def _follow_records(self, fid: int, since: int) -> None:
        """install_on_turn: read the records above ``since`` WITHOUT their blobs. The learner
        then knows the head, its digest and term and the coverage plan of every version, which
        is all it needs to know when its turn comes; the bytes are fetched by ``_install_for_turn``."""
        items = self._trunk_transport.poll_records(fid, since, include_blobs=False)
        proofs = getattr(self._trunk_transport, "last_record_proofs", None) or {}
        for rec, _blob in items:
            v = int(rec.version)
            if v <= self._frag_version[fid]:
                continue
            self._frag_version[fid] = v
            self._frag_cov[fid] = self._coverage_plan_of(fid, rec)
            self._frag_digest[fid] = str(rec.digest)
            self._frag_term[fid] = max(self._frag_term[fid], int(rec.term))
            self.telemetry.fragment_versions[fid] = v
            self.telemetry.plan_records += 1
            try:
                self.telemetry.plan_record_bytes += len(rec.canonical_bytes())
            except Exception:  # noqa: BLE001 - accounting only
                pass
            if (fid, v) not in self._seen_receipt_keys and len(self.telemetry.signed_receipts) < 64:
                self._seen_receipt_keys.add((fid, v))
                from mesh.runtime.trunk_syncer.wire import ACCEPTED as _ACC
                self.telemetry.signed_receipts.append({
                    "fragment_id": fid, "version": v, "prev_digest": str(rec.prev_digest),
                    "digest": str(rec.digest), "blob_cid": str(rec.blob_cid), "kind": str(rec.kind),
                    "proof": proofs.get(f"{fid}:{v}"),
                    "accepted_offer_ids": [str(c.offer_id) for c in rec.contributors if c.disposition == _ACC],
                })

    def _fetch_chain(self, fid: int, since: int, target: int) -> tuple[bool, int]:
        """Blobs of versions ``since+1 .. target``: (complete, bytes). Incomplete when the relay
        no longer holds one of them (its blob retention) or a blob does not match its record."""
        if target <= since:
            return True, 0
        items = self._trunk_transport.poll_records(fid, since, max_records=target - since, include_blobs=True)
        got, nbytes = since, 0
        for rec, blob in items:
            v = int(rec.version)
            if v != got + 1 or v > target:
                break
            if rec.kind == KIND_UPDATE and rec.blob_cid:
                if not blob or cid_of(blob) != rec.blob_cid:
                    break
                nbytes += len(blob)
            got = v
        return got == target, nbytes

    def _install_composed(self, fid: int, base: int, target: int) -> bool:
        """Sealed sync_compact: versions ``base+1 .. target`` as ONE delta a mirror composes from the
        published blobs the records name. This learner holds no state to install into, so it checks
        what it can: the records are the consecutive chain, the answer is a well-formed delta for a
        fragment of this size. (The real learner installs it and checks the signed digest.) False when
        the chain has fewer than two blobs or no mirror composes it: the caller reads the chain."""
        from mesh.runtime.trunk_syncer import compact as _compact
        from mesh.runtime.trunk_syncer import install as _install
        tel = self.telemetry
        items = self._trunk_transport.poll_records(fid, base, max_records=target - base, include_blobs=False)
        chain, expect = [], base + 1
        for rec, _none in items:
            if int(rec.version) != expect or expect > target:
                break
            chain.append(rec)
            expect += 1
        if expect != target + 1:
            return False
        updates = [r for r in chain if r.kind == KIND_UPDATE and r.blob_cid]
        if len(updates) < 2:
            return False
        blob, _url = _compact.fetch_composed(self._dist, [str(r.blob_cid) for r in updates], updates[-1].stats)
        from mesh.runtime.trunk_syncer import dist as _dist
        tel.dist_stats = _dist.merge_snapshots(getattr(self, "_dist_earlier", None), self._dist.snapshot())
        if blob is None:
            tel.install_composed_unavailable += 1
            return False
        tel.bytes_received += len(blob)
        tel.install_bytes_composed += len(blob)
        try:
            numel = int(_install.blob_numel(blob))
        except Exception:  # noqa: BLE001 - not a delta at all
            numel = -1
        if numel != int(sum(int(n) for n in self.layouts[fid].numels)):
            tel.refusals_by_status["trunk_install:composed_malformed"] += 1
            _compact.report_bad(self._dist, _url, len(blob))
            return False
        tel.installs_composed += 1
        tel.install_composed_versions += len(chain)
        return True

    def _install_for_turn(self, fid: int, target: int, *, ahead: bool = False) -> bool:
        """Bring the held base of ``fid`` to version ``target`` with ONE install: the chain of
        blobs when at most ``INSTALL_CHAIN_MAX`` versions behind, else the newest absolute at or
        below ``target`` and the blobs after it. Every byte fetched is counted, also on failure."""
        base = int(self._frag_base_v[fid])
        target = int(target)
        if target <= base:
            return True
        gap = target - base
        t0 = time.monotonic()
        ok, used_absolute = False, False
        try:
            if 2 <= gap <= int(getattr(self, "_sync_compact_max", 0)) and self._dist is not None:
                ok = self._install_composed(fid, base, target)
            if not ok and gap <= INSTALL_CHAIN_MAX:
                ok, nbytes = self._fetch_chain(fid, base, target)
                self.telemetry.bytes_received += nbytes
                self.telemetry.install_bytes_chain += nbytes
            if not ok:
                try:
                    abs_v, blob = self._trunk_transport.fetch_absolute(fid, target)
                    abs_v = int(abs_v)
                except TrunkTransportError:
                    abs_v, blob = -1, b""          # the relay holds no absolute at or below the target
                self.telemetry.bytes_received += len(blob)          # paid for even when it turns out too old
                self.telemetry.install_bytes_absolute += len(blob)
                del blob
                if abs_v > base:
                    used_absolute = True
                    ok, nbytes = self._fetch_chain(fid, abs_v, target)
                    self.telemetry.bytes_received += nbytes
                    self.telemetry.install_bytes_absolute += nbytes
                elif gap > INSTALL_CHAIN_MAX:
                    # no absolute newer than the held base: the long chain, if the relay still holds it
                    ok, nbytes = self._fetch_chain(fid, base, target)
                    self.telemetry.bytes_received += nbytes
                    self.telemetry.install_bytes_chain += nbytes
        except Exception as exc:
            self.telemetry.refusals_by_status[f"trunk_install:{type(exc).__name__}"] += 1
            ok = False
        self.telemetry.install_seconds += time.monotonic() - t0
        if not ok:
            self.telemetry.install_failed += 1
            return False
        self._frag_base_v[fid] = target
        self.telemetry.installs += 1
        if used_absolute:
            self.telemetry.installs_absolute += 1
        else:
            self.telemetry.installs_chain += 1
        if ahead:
            self.telemetry.installs_ahead += 1
        self.telemetry.install_gaps.append(gap)
        if len(self.telemetry.install_gaps) > 1024:
            self.telemetry.install_gaps = self.telemetry.install_gaps[-512:]
        if target == int(self._frag_version[fid]):
            jrec = {
                "participant_id": self.telemetry.participant_id, "node_id": self.telemetry.node_id,
                "incarnation": self.telemetry.incarnation, "step": self.telemetry.steps, "fragment_id": fid,
                "version": target, "digest": str(self._frag_digest[fid]), "kind": "update", "ts_ns": time.time_ns(),
            }
            self.telemetry.install_journal.append(jrec)
            with self._journal_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(jrec, sort_keys=True) + "\n")
        return True

    def _install_ahead(self, frag_ids: Sequence[int]) -> None:
        """One round before a turn the learner already knows it is next (same rotation, same
        salt): it fetches the base of the open round then, so that when its own round opens it
        needs one more blob instead of a whole install inside the round's clock."""
        node_id = int(self.telemetry.node_id)
        for fid in frag_ids:
            if self.stop_event.is_set():
                return
            plan = self._frag_cov[fid]
            head = int(self._frag_version[fid])
            if plan is None or head <= int(self._frag_base_v[fid]):
                continue
            strata, start, salt = plan
            if int(strata) <= 1 or salt is None or head + 1 >= int(start) + int(strata):
                continue                       # the next round starts another rotation: salt not known yet
            if _COV.scheduled(salt, int(fid), head + 1, node_id, int(strata)):
                self._install_for_turn(fid, head, ahead=True)

    def _coverage_plan_of(self, fid: int, rec: Any) -> tuple[int, int, str | None]:
        """(strata, rotation start, salt) a record stamps for the round that
        opens at its version. The salt of a rotation is the digest of its
        first version: this record's own when it starts one, the genesis
        digest for the rotation that starts at version 0 (open to everybody),
        the one already held otherwise; None when the learner joined after the
        rotation started (it sits that rotation out, as the home expects)."""
        version = int(rec.version)
        strata, start = _COV.plan_from_stats(getattr(rec, "stats", None), version)
        held = self._frag_cov.get(fid)
        if start == version:
            return strata, start, str(rec.digest)
        if start == 0:
            return strata, start, str(self.genesis_digests[fid])
        if held is not None and held[1] == start and held[2] is not None:
            return strata, start, held[2]
        return strata, start, None

    def _read_coverage_plan(self, fid: int) -> None:
        """Fetch the record of the fragment's current version (no blob) for its plan."""
        version = int(self._frag_version[fid])
        if version <= 0:
            return
        try:
            items = self._trunk_transport.poll_records(fid, version - 1, max_records=1, include_blobs=False)
        except Exception as exc:
            self.telemetry.refusals_by_status[f"trunk_plan_read:{type(exc).__name__}"] += 1
            return
        for rec, _blob in items:
            if int(rec.version) == version:
                self._frag_cov[fid] = self._coverage_plan_of(fid, rec)

    def _poll_moved_fragments(self, frag_ids: Sequence[int]) -> None:
        """One batched head read for every fragment, then the record poll for
        the fragments whose head is past the installed version."""
        if self._trunk_transport is None:
            return
        try:
            heads = self._trunk_transport.batch_heads(list(frag_ids))
        except Exception as exc:
            self.telemetry.refusals_by_status[f"trunk_batch_heads:{type(exc).__name__}"] += 1
            for fid in frag_ids:
                if self.stop_event.is_set():
                    return
                self._poll_single_fragment(fid)
            return
        for fid in frag_ids:
            if self.stop_event.is_set():
                return
            head = heads.get(int(fid))
            if head is None:
                continue
            head_version = max(int(head[0]), int(getattr(head, "authoritative_version", head[0])))
            if head_version > self._frag_version[fid]:
                self._poll_single_fragment(fid)

    def _poll_trunk_updates(self, *, initial_catchup: bool = False) -> None:
        if initial_catchup and self._join_fanout and self._trunk_transport is not None:
            self._catch_up_together(self._join_fanout)
            return
        for fid in self.layouts:
            if self.stop_event.is_set():
                return
            self._poll_single_fragment(fid, catchup=initial_catchup)

    def _sample_routed_expert(self, step: int) -> tuple[int, int, int]:
        """Sample (layer, expert, global_idx) from a Zipf-skewed MoE router distribution."""
        n_layers = max(1, int(self.behavior.expert_layers))
        n_experts = max(1, int(self.behavior.expert_count))
        layer = (self.telemetry.node_id + step) % n_layers
        alpha = float(self.behavior.router_skew_alpha)
        if alpha <= 0.0 or n_experts <= 1:
            expert = (self.telemetry.node_id + step) % n_experts
        else:
            # Inverse-CDF approximation of Zipf(alpha) over 0..n_experts-1, permuted per layer
            u = max(1e-9, self._rng.random())
            rank = int((n_experts ** (1.0 - (u ** (1.0 / (1.0 + alpha))))) - 1.0)
            rank = max(0, min(n_experts - 1, rank))
            expert = (rank + layer * 7) % n_experts
        return layer, expert, layer * n_experts + expert

    def _priority_bitmap_b64(self) -> str:
        """Encode this learner's routed expert subset as a compact base64 priority bitmap."""
        total = max(8, int(self.behavior.expert_layers) * int(self.behavior.expert_count))
        buf = bytearray((total + 7) // 8)
        for idx in self._routed_experts:
            if 0 <= idx < total:
                buf[idx >> 3] |= 1 << (idx & 7)
        return base64.b64encode(bytes(buf)).decode("ascii")

    def _evidence_seq_kwargs(self, dest_cid: int | None = None) -> dict[str, Any]:
        """Sealed update_guards: the signed per-identity sequence number and, under grant-bound
        weights, the completed grants this delivery cites (same helpers as the real client)."""
        from mesh.guards.evidence_auth import evidence_grant_ids, next_evidence_seq
        seq = next_evidence_seq(self._run_object, self.telemetry.participant_id, self.telemetry.incarnation)
        if seq is None:
            return {}
        gids = evidence_grant_ids(self._run_object, self.telemetry.participant_id, self.telemetry.incarnation,
                                  f"owner:{int(dest_cid) if dest_cid is not None else -1}")
        return {"evidence_seq": seq, **({"grant_ids": gids} if gids else {})}

    def _sign_evidence(self, *, run_id: str, dest_cid: int, idem: str, raw: bytes) -> bytes:
        """The sender's signature binding its session proof to this delivery (b"" outside the learner tier)."""
        if self._learner_client is None:
            return b""
        from mesh.control import learner_tier as _LT
        proof = self._learner_client.proof()
        if not proof:
            return b""
        return _LT.sign_expert_evidence_auth(
            run_id=run_id,
            participant_id=self.telemetry.participant_id,
            incarnation=self.telemetry.incarnation,
            dest_composer=dest_cid,
            idempotency_key=idem,
            payload_digest=hashlib.sha256(raw).digest(),
            learner_seed=bytes(self._identity.seed),
            learner_proof=proof,
            **self._evidence_seq_kwargs(dest_cid),
        )

    def _send_evidence(self, *, run_id: str, wire_key: str, evl_cid: int, dest_cid: int, idem: str, raw: bytes, ev_auth: bytes) -> bool:
        """Deliver one evidence frame to the owner's mailbox through the relay."""
        ev_hdr = pb.Header(
            run_id=run_id,
            membership_epoch=1,
            round_key=wire_key,
            weight=1.0,
            composer_id=evl_cid,
            dest_composer=dest_cid,
            node_id=evl_cid,
            idempotency_key=idem,
            kind="evidence",
            total_bytes=len(raw),
            dtype="opaque",
            signed_rpc_auth=ev_auth,
        )
        ev_ack = self._evl_stub.Deliver(iter([pb.Frame(header=ev_hdr, payload=raw)]), timeout=10.0)
        if ev_ack.accepted:
            self.telemetry.expert_evidence_sent += 1
            self.telemetry.bytes_sent += len(raw)
            return True
        self.telemetry.refusals_by_status[f"evl_deliver:{ev_ack.error or 'rejected'}"] += 1
        return False

    def _exercise_expert_fold(self, step: int) -> None:
        if self._evl_stub is None or not self.behavior.enable_experts:
            return
        if self.behavior.expert_kit_evidence:
            return __import__("mesh.sim.kit_expert_learner", fromlist=["exercise"]).exercise(self, step)
        run_id = str(self._binding.get("run_id", ""))
        if not run_id:
            return
        layer, expert, global_idx = self._sample_routed_expert(step)
        self._routed_experts.add(global_idx)
        payload_sz = max(64, int(self.behavior.expert_payload_bytes))
        raw, sha = build_expert_fold_payload(
            seed=self.endpoints.seed,
            participant_id=self.telemetry.participant_id,
            incarnation=self.telemetry.incarnation,
            step=step,
            layer=layer,
            expert=expert,
            payload_bytes=payload_sz,
        )
        wire_key = f"l{layer}_e{expert}"
        evl_cid = (int(self.telemetry.node_id) % 800_000) + 1
        idem = f"sim-exp-{self.telemetry.node_id}-{self.telemetry.incarnation}-{step}-{wire_key}"

        # Deliver real verifiable evidence to the real dynamic expert owner that legally holds
        # (layer, expert) under physical_owner(expert, n_owners, layer_index=layer)
        if self.endpoints.owner_composers:
            from mesh.runtime.active_assignment import physical_owner

            owner_idx = int(physical_owner(expert, len(self.endpoints.owner_composers), layer_index=layer))
            dest_cid = int(self.endpoints.owner_composers[owner_idx % len(self.endpoints.owner_composers)])
        else:
            dest_cid = 0
        if self._identity is not None:
            try:
                ev_auth = self._sign_evidence(run_id=run_id, dest_cid=dest_cid, idem=idem + "-ev", raw=raw)
                self._send_evidence(run_id=run_id, wire_key=wire_key, evl_cid=evl_cid, dest_cid=dest_cid,
                                    idem=idem + "-ev", raw=raw, ev_auth=ev_auth)
            except grpc.RpcError as exc:
                self.telemetry.refusals_by_status[f"evl_deliver_rpc:{exc.code().name}"] += 1
                self._evl_relay_failed(exc)
            except Exception as exc:
                self.telemetry.refusals_by_status[f"evl_deliver:{type(exc).__name__}"] += 1

        # Only publish directly from learners if no real owner processes are configured (legacy unit tests)
        if not self.endpoints.owner_composers:
            header = pb.Header(
                run_id=run_id,
                membership_epoch=1,
                round_key=wire_key,
                weight=1.0,
                composer_id=evl_cid,
                node_id=evl_cid,
                idempotency_key=idem,
                kind="state",
                total_bytes=len(raw),
                dtype="opaque",
            )
            try:
                ack = self._evl_stub.PublishState(
                    iter([pb.Frame(header=header, payload=raw)]),
                    timeout=10.0,
                )
                if ack.accepted:
                    self.telemetry.expert_folds_published += 1
                    self.telemetry.bytes_sent += len(raw)
                    if len(self.telemetry.expert_payloads) < 16 and len(raw) <= 65536:
                        self.telemetry.expert_payloads.append(raw)
                else:
                    self.telemetry.refusals_by_status[f"evl_pub:{ack.error or 'rejected'}"] += 1
            except grpc.RpcError as exc:
                self.telemetry.refusals_by_status[f"evl_pub_rpc:{exc.code().name}"] += 1
            except Exception as exc:
                self.telemetry.refusals_by_status[f"evl_pub:{type(exc).__name__}"] += 1

        # Peer sync pull via SyncExperts with routed priority bitmap + strict verification
        try:
            from mesh.sim.expert_owner import verify_owner_fold_state

            if not hasattr(self, "_evl_have"):
                self._evl_have: dict[str, int] = {}
            req = pb.SyncExpertsRequest(
                run_id=run_id,
                composer_id=evl_cid,
                have=dict(self._evl_have),
                want_all=True,
                max_bytes=max(2 * 1024 * 1024, payload_sz * 4),
            )
            md = [("x-evl-priority-bitmap", self._priority_bitmap_b64())]
            for resp in self._evl_stub.SyncExperts(req, metadata=md, timeout=10.0):
                for item in resp.items:
                    if not (item.inline and item.payload):
                        continue
                    raw_p = bytes(item.payload)
                    self.telemetry.bytes_received += len(raw_p)
                    self.telemetry.expert_folds_installed += 1
                    try:
                        fields = verify_owner_fold_state(raw_p)
                        self.telemetry.expert_folds_verified += 1
                        wk = str(fields.get("wire_key") or item.wire_key)
                        nv = int(fields.get("base_version") or item.new_version)
                        if wk and nv > self._evl_have.get(wk, 0):
                            self._evl_have[wk] = nv
                    except Exception as exc:
                        self.telemetry.refusals_by_status[f"evl_verify:{type(exc).__name__}"] += 1
                        self.telemetry.errors.append(f"evl_verify_fail: {exc}")
                if resp.done:
                    break
        except grpc.RpcError as exc:
            self.telemetry.refusals_by_status[f"evl_sync_rpc:{exc.code().name}"] += 1
            self._evl_relay_failed(exc)
        except Exception as exc:
            self.telemetry.refusals_by_status[f"evl_sync:{type(exc).__name__}"] += 1

    def _close_connections(self) -> None:
        self._drop_ahead()
        _conns, self._canon_conns = dict(self._canon_conns), {}
        for _conn in _conns.values():
            try:
                _conn.close()
            except Exception:  # noqa: BLE001
                pass
        if self._learner_client is not None:
            try:
                self._learner_client.stop_keepalive()     # a learner that left or crashed renews nothing
            except Exception:  # noqa: BLE001
                pass
        if getattr(self, "_dist", None) is not None:
            try:
                from mesh.runtime.trunk_syncer import dist as _dist

                # what this session's fetcher counted is kept: a learner that joins again makes a new one
                self._dist_earlier = _dist.merge_snapshots(getattr(self, "_dist_earlier", None), self._dist.snapshot())
                self._dist.close()
            except Exception:  # noqa: BLE001
                pass
            self._dist = None
        if getattr(self, "_swarm", None) is not None:
            try:
                self._swarm.stop()
            except Exception:
                pass
            self._swarm = None
        if self._trunk_transport is not None:
            try:
                self._trunk_transport.close()
            except Exception:
                pass
            self._trunk_transport = None
        if self._grant_channel is not None:
            if not self._grant_shared:
                try:
                    self._grant_channel.close()
                except Exception:
                    pass
            self._grant_channel = None
            self._grant_transport = None
        self._grant_shared = False
        self._evl_relay = None
        if self._evl_channel is not None:
            try:
                self._evl_channel.close()
            except Exception:
                pass
            self._evl_channel = None
            self._evl_stub = None
        if self._pool is not None:
            try:
                self._pool.close()
            except Exception:
                pass
            self._pool = None
        self._sink = None
        self._learner_client = None

    def _rotate_grant_channel(self) -> None:
        if not self.endpoints.trunk_relays or self._signer is None:
            return
        from mesh.data.trainer import GrpcGrantTransport

        if self._grant_shared and self._latency is not None and self._pool is not None:
            # relays by measured round trip: the relay just used is ranked last and the next nearest taken
            self._latency.note_failed(getattr(self, "_grant_endpoint", ""))
            self._use_grant_relay(self._relays_in_use()[0])
            return
        if self._grant_channel is not None:
            try:
                self._grant_channel.close()
            except Exception:
                pass
        self._grant_relay_idx = (self._grant_relay_idx + 1) % len(self.endpoints.trunk_relays)
        grant_ep = self.endpoints.trunk_relays[self._grant_relay_idx]
        from mesh.runtime.backbone.tls import make_grpc_channel
        self._grant_channel = make_grpc_channel(grant_ep)
        self._grant_transport = GrpcGrantTransport(
            self._grant_channel,
            self._signer.sign,
            timeout_s=15.0,
            learner_proof_provider=(self._learner_client.proof if self._learner_client is not None else None),
        )

    def run(self) -> LearnerTelemetry:
        """Execute full learner lifecycle (join -> train/sync -> leave/crash -> optional rejoin)."""
        if self.behavior.join_delay_s > 0:
            if self._sleep(self.behavior.join_delay_s):
                return self.telemetry

        is_rejoin = False
        while not self.stop_event.is_set():
            session_start = time.monotonic()
            try:
                self._boot_and_join(is_rejoin=is_rejoin)
            except Exception as exc:
                self.telemetry.errors.append(f"boot_join: {type(exc).__name__}: {exc}")
                self._close_connections()
                if self._sleep(1.0):
                    break
                continue

            if not self.telemetry.joined or self.stop_event.is_set():
                self._close_connections()
                break

            live_start_rel = time.monotonic() - self._worker_t0
            self._session_live_t0 = time.monotonic()
            self.telemetry.currently_live = True
            frag_ids = sorted(self.layouts)
            if int(self.behavior.offer_fragments) > 0:
                frag_ids = frag_ids[: int(self.behavior.offer_fragments)]
            n_frags = len(frag_ids)
            H = max(1, int(self.behavior.steps_per_round))
            _lth = self._run_object.get("legacy_trunk_home") or {}
            coverage_spread = bool(_lth.get("coverage_spread", False))
            self._coverage_spread_on = coverage_spread
            self._install_on_turn = coverage_spread and bool(_lth.get("install_on_turn", False))
            # sealed sync_compact: a turn install of two or more versions is ONE delta composed by a mirror
            self._sync_compact_max = int((_lth.get("sync_compact") or {}).get("max_chain", 0) or 0) if self._install_on_turn else 0
            if not self._install_on_turn:
                self._start_swarm(_lth.get("trunk_swarm"))
                self._start_dist(_lth.get("dist_mirrors"))
            elif self._sync_compact_max >= 2:
                self._start_dist(_lth.get("dist_mirrors"))
            if int(_lth.get("publication_zstd_level", 0) or 0) > 0 and self._trunk_transport is not None:
                self._trunk_transport.accept_zstd_absolute = True       # sealed: absolutes through zstd
            if isinstance(_lth.get("relay_egress_budget"), dict) and self._trunk_transport is not None:
                self._trunk_transport.reader_id = str(int(self.telemetry.node_id))   # sealed: name this node on reads
            if str(_lth.get("offer_coding", "") or "") == "compact1":
                # sealed offer_coding: canonical frames, uploaded in the compact coding by the transport
                self._offer_canonical = True
                if self._trunk_transport is not None:
                    self._trunk_transport.offer_coding = "compact1"
            if coverage_spread:
                # the rotation that starts at version 0 has the sealed strata count and the genesis digest as salt
                genesis_m = _COV.genesis_strata(int(_lth.get("coverage_min_strata", 0) or 0))
                for fid in frag_ids:
                    held = self._frag_cov.get(fid)
                    if self._frag_version[fid] == 0 and held is not None and held[1] == 0:
                        self._frag_cov[fid] = (genesis_m, 0, str(self.genesis_digests[fid]))
            self._last_hb_ts = time.monotonic()
            last_poll = time.monotonic()
            hb_period = max(1.0, float(self._run_object.get("timing", {}).get("T_hb", 5000)) / 1000.0 * 0.6)
            from mesh.control import learner_tier as _LT
            if _LT.is_enabled(self._run_object):
                vouch_s = float(_LT.optional(self._run_object)["vouch_period_ms"]) / 1000.0
                hb_period = max(0.5, min(hb_period, vouch_s * 0.6))
            self._hb_period_s = hb_period

            try:
                while not self.stop_event.is_set():
                    if self.behavior.leave_after_s > 0 and (time.monotonic() - session_start) >= self.behavior.leave_after_s:
                        break
                    # Simulate training step compute time (+ jitter + optional stall)
                    step_dt = max(
                        0.005,
                        self.behavior.step_time_s + self._rng.uniform(-self.behavior.step_jitter_s, self.behavior.step_jitter_s),
                    )
                    if self.behavior.stall_prob > 0 and self._rng.random() < self.behavior.stall_prob:
                        step_dt += self.behavior.stall_duration_s
                    _ss0 = time.monotonic()
                    if self._sleep_step(step_dt):
                        break

                    self.telemetry.steps += 1
                    step = self.telemetry.steps
                    self._latency_tick()

                    # Periodic signed heartbeat with advancing progress
                    now_m = time.monotonic()
                    _ss1 = now_m
                    if (now_m - self._last_hb_ts) >= hb_period:
                        self._send_heartbeat(progress=step + 1)
                        self._last_hb_ts = time.monotonic()
                    _ss2 = time.monotonic()

                    # Real grants & grant-bound verified corpus fetch
                    _gev = int(self.behavior.grant_every_steps)
                    if self._grant_policy is not None:
                        _cad = (lambda n: (n % _gev == 1) if _gev > 1 else (n == 1 or n % 4 == 0))
                        self._grants_step_gated(_cad(step), _cad(step + 1))
                        now_m = time.monotonic()
                        if (now_m - self._last_hb_ts) >= hb_period:
                            self._send_heartbeat(progress=step + 1)
                            self._last_hb_ts = time.monotonic()
                    elif (step % _gev == 1 or self._active_grants) if _gev > 1 else (step == 1 or step % 4 == 0 or self._active_grants):
                        self._exercise_grants_and_corpus()
                        now_m = time.monotonic()
                        if (now_m - self._last_hb_ts) >= hb_period:
                            self._send_heartbeat(progress=step + 1)
                            self._last_hb_ts = time.monotonic()

                    _ss3 = time.monotonic()
                    if coverage_spread:
                        # Sealed coverage schedule: offer only to rounds this identity is scheduled for
                        offers_t0 = time.monotonic()
                        for fid in self._coverage_due(frag_ids, step):
                            if time.monotonic() - offers_t0 > COVERAGE_RECHECK_AFTER_S:
                                break       # a slow send: the versions read before it are old, look again
                            self._coverage_mark_offered(frag_ids, fid)
                            self._submit_trunk_offer(fid, step=step)
                    else:
                        # Staggered trunk offer: fragment p every H steps (offset by p % H)
                        for fid in sweep_due_fragments(step, frag_ids, H):
                            self._submit_trunk_offer(fid, step=step)

                    _ss4 = time.monotonic()
                    # Poll trunk versions periodically
                    if coverage_spread:
                        # The schedule is keyed by fragment version, so a new version must be
                        # seen promptly: one batched head read, then records only where it moved.
                        if (now_m - last_poll) >= max(0.5, self.behavior.step_time_s):
                            self._poll_moved_fragments(frag_ids)
                            if self._install_on_turn:
                                self._install_ahead(frag_ids)
                            last_poll = now_m
                    elif (now_m - last_poll) >= max(0.5, self.behavior.step_time_s * 2.0):
                        if self._join_fanout:
                            # Sealed wide_area.join_fanout: one batched head read for all fragments and the
                            # record poll only where a head moved (the production trunk learner's sealed
                            # multi_fragment_poll), instead of six polls one after the other.
                            self._poll_moved_fragments(frag_ids)
                        else:
                            # Poll a rotating slice of fragments to keep RPCs smooth
                            slice_start = (step * 4) % n_frags
                            for off in range(min(n_frags, 6)):
                                self._poll_single_fragment(frag_ids[(slice_start + off) % n_frags])
                        last_poll = now_m

                    _ss5 = time.monotonic()
                    # Periodic expert evidence delivery to real owner & folded state pull
                    if self.behavior.enable_experts and self.behavior.expert_fold_every_steps > 0 and step % self.behavior.expert_fold_every_steps == 0:
                        self._exercise_expert_fold(step)
                    _ss6 = time.monotonic()
                    if (_ss6 - _ss1 > 4.0 or (_ss1 - _ss0) - step_dt > 4.0) and len(self.telemetry.slow_steps) < SLOW_STEPS_KEPT:
                        self.telemetry.slow_steps.append([round(v, 2) for v in (
                            _ss6 - self._worker_t0, (_ss1 - _ss0) - step_dt, _ss2 - _ss1, _ss3 - _ss2, _ss4 - _ss3,
                            _ss5 - _ss4, _ss6 - _ss5)])
            except _MidGrantCrash:
                pass
            finally:
                self.telemetry.currently_live = False
                self.telemetry.live_intervals_s.append([live_start_rel, time.monotonic() - self._worker_t0])
                if self._grant_policy is not None and self._active_grants:
                    # The session is over: a grant still in hand (the reserve, or one being completed)
                    # belongs to this incarnation and is left to the authority to reclaim as abandoned.
                    tel = self.telemetry.grant_retry
                    tel["grants_left_at_session_end"] = int(tel.get("grants_left_at_session_end", 0)) + len(self._active_grants)
                    self._active_grants.clear()
                self._grant_retry_due = None
                self._grant_work_due = False
                self._close_connections()

            if self.stop_event.is_set():
                break

            if self.behavior.crash_without_goodbye:
                self.telemetry.crashed = True
            else:
                self.telemetry.left = True
                self._release_admission()

            if self.behavior.rejoin_after_s > 0:
                if self._sleep(self.behavior.rejoin_after_s):
                    break
                is_rejoin = True
                continue
            break

        _serve = getattr(self, "_dist_serve_proc", None)       # sealed volunteers: this learner's serve process ends with it
        if _serve is not None:
            try:
                self.telemetry.dist_serve_status = json.loads((self.volume / "serve_status.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            if _serve.poll() is None:
                _serve.terminate()
        return self.telemetry


class SyntheticLearnerPool:
    """Packs many ``SyntheticLearner`` instances into one OS process (threads, shared layouts & pxp2p)."""

    def __init__(
        self,
        behaviors: Sequence[LearnerBehavior],
        endpoints: ClusterEndpoints,
        *,
        work_dir: Path,
        stop_event: threading.Event | None = None,
        learner_factory: Any = None,
    ) -> None:
        self.behaviors = list(behaviors)
        self.endpoints = endpoints
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.stop_event = stop_event or threading.Event()
        if not self.endpoints.shared_worker_t0:
            self.endpoints.shared_worker_t0 = time.monotonic()
        # Load layouts and trust anchors ONCE per OS process (shared read-only across all learners!)
        if self.endpoints.shared_layouts is None or self.endpoints.shared_genesis_digests is None:
            layouts, digests, _ = load_layouts_from_genesis(self.endpoints.genesis_dir)
            self.endpoints.shared_layouts = layouts
            self.endpoints.shared_genesis_digests = digests
        if self.endpoints.shared_trust_anchors is None:
            root = SS.read_image_root(self.endpoints.trust_dir)
            disc = DiscoveryClient(self.endpoints.sidecar_ctl, timeout=20.0)
            self.endpoints.shared_trust_anchors = _fetch_anchors_with_retry(root, disc, self.stop_event)
        if (
            self.endpoints.shared_canon_manifest is None
            and self.endpoints.canon_signed_manifest_path is not None
            and Path(self.endpoints.canon_signed_manifest_path).is_file()
        ):
            try:
                from mesh.data.canon_trust import verify_canon_manifest

                # Verify signed canon manifest against control_pubkey once per worker process
                raw_env = Path(self.endpoints.canon_signed_manifest_path).read_bytes()
                # Also decode run_object from trust anchors or wait until learner adopts
                disc = DiscoveryClient(self.endpoints.sidecar_ctl, timeout=20.0)
                head_keeper = SS.HeadKeeper(
                    self.endpoints.shared_trust_anchors,
                    disc,
                    floor_path=self.work_dir / "_pool_head_floor",
                    store=SS.ClosureStore(self.work_dir / "_pool_closure"),
                    supported_run_versions=(1, 2),
                )
                head_keeper.cancel = self.stop_event
                head_keeper.deadline = time.monotonic() + 30.0
                acc = head_keeper.adopt()
                man_obj, _ = verify_canon_manifest(
                    raw_env,
                    control_pubkey=bytes(self.endpoints.shared_trust_anchors.control_pubkey),
                    run_object=acc.run_object,
                )
                self.endpoints.shared_canon_manifest = man_obj
            except Exception as exc:
                logger.warning("worker shared canon manifest pre-verify failed: %s", exc)

        self.learners: list[SyntheticLearner] = [
            (learner_factory or SyntheticLearner)(
                b,
                self.endpoints,
                volume_dir=self.work_dir / f"vol_{b.label}",
                stop_event=self.stop_event,
            )
            for b in self.behaviors
        ]
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        self._threads = []
        for learner in self.learners:
            t = threading.Thread(
                target=learner.run,
                name=f"synth-{learner.behavior.label}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def stop(self, timeout_s: float = 15.0) -> list[LearnerTelemetry]:
        self.stop_event.set()
        deadline = time.monotonic() + timeout_s
        for t in self._threads:
            rem = max(0.05, deadline - time.monotonic())
            t.join(timeout=rem)
        return [l.telemetry for l in self.learners]

    def snapshot_telemetry(self) -> list[dict[str, Any]]:
        return [l.telemetry.summary_dict() for l in self.learners]
