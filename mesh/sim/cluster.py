"""Real syncer-side cluster orchestrator with ZERO pre-sealed participant identities.

Starts and manages the real trusted-side fleet stack:
  - 3-voter etcd cluster (via ``ops/launch/fine3/launch_common.py etcd``)
  - Small authentic ``canon_blocks:1`` corpus fixture + sealed val artifacts
  - Streaming ``trunk-genesis-v1`` manifest for ANY shape in the registry
  - Zero-learner offline ceremony (``validator_quorum`` + ``open_admission`` +
    class-only ``capability_limits`` v3 + ``trunk_authority='legacy_home'`` +
    ``data_source='canon_server'``) — ZERO participant identities anywhere
  - R real relays (``mesh.runtime.backbone.run_backbone --dyn-enable`` + ``pxp2p``)
  - T real sharded trunk homes (``ops/a1/run_syncer_home.py`` with empty roster,
    ``MESH_TRUNK_AUTO_LEARNERS=1``, ``MESH_TRUNK_QUORUM_OWNERS=0``)
  - Real HTTPS+Ed25519 corpus origin + C replicas
  - Trusted ``ValidatorAdmissionAuthority`` HTTP server writing ``admit/<pid>`` to etcd
  - Shared local ``pxp2p`` sidecar(s) for packed synthetic learner workers

Every spawned process is recorded in ``<work_dir>/pids.json`` and torn down by
exact PID (never ``pkill``).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.control.client import EtcdControlStore
from mesh.control.trunk_authority import lambda_profile_policy
from mesh.sim.validator_node import pinned_https_json
from mesh.data.canon_schedule import (
    CANON_TOKENIZER,
    PRODUCTION_EOS,
    PRODUCTION_SEQ_LEN,
    PRODUCTION_TOKENIZER,
    PRODUCTION_VOCAB,
)
from mesh.data.packed_docs import PackedDocsConfig
from mesh.participant.backends.synthetic.layout import (
    shape_geometry,
    write_synthetic_genesis,
)
from mesh.runtime.backbone.trunk_auth import write_ed25519_keypair
from mesh.runtime.trunk_home_map import home_map_document
from mesh.wire import cbor, envelope, ids
from ops.data.corpus10t.canon.blockfmt import BlockWriter, MemberBlocks
from ops.eval.val_contract import PACKING_NONE, seal as seal_val_contract
from mesh.runtime.backbone.dyn_relay.admission_mount import (
    ADMISSION_SEAL_FILE,
    sign_admission_seal,
)
from ops.fleet.artifacts import ceremony as _ceremony
from ops.fleet.artifacts.ceremony import (
    assemble,
    load_spec,
    prepare,
    validate_run_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def find_etcd_bin() -> Path:
    env_bin = os.environ.get("DYN_ETCD_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    candidates = [
        Path("/data/parallax/s56_scale/bin/etcd"),
        REPO_ROOT.parent.parent / "_tools" / "etcd" / "etcd-v3.5.17-darwin-arm64" / "etcd",
        REPO_ROOT.parent.parent / "_tools" / "etcd" / "etcd",
        Path("/opt/parallax/mesh/_tools/etcd/etcd-v3.5.17-darwin-arm64/etcd"),
        Path("/opt/homebrew/bin/etcd"),
        Path("/usr/local/bin/etcd"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    found = shutil.which("etcd")
    if found:
        return Path(found)
    raise RuntimeError("etcd binary not found (set DYN_ETCD_BIN)")


def find_pxp2p_bin() -> Path:
    env_bin = os.environ.get("PARALLAX_PXP2P", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    candidates = [
        Path("/data/parallax/s56_scale/bin/pxp2p"),
        REPO_ROOT / "pxp2p" / "target" / "release" / "pxp2p",
        REPO_ROOT / "pxp2p" / "target" / "debug" / "pxp2p",
        Path("/opt/parallax/mesh/pxp2p/target/release/pxp2p"),
        Path("/opt/parallax/mesh/pxp2p/target/release/pxp2p"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    found = shutil.which("pxp2p")
    if found:
        return Path(found)
    raise RuntimeError("pxp2p binary not found (set PARALLAX_PXP2P)")


_ALLOCATED_PORTS: set[int] = set()


def alloc_ports(count: int, host: str = "127.0.0.1") -> list[int]:
    """Allocate distinct TCP ports outside the Linux ephemeral range (32768..60999)
    so outbound TCP connections opened during cluster boot never collide with
    pre-allocated listener ports for relays, trunk homes, or corpus servers."""
    import random as _rnd

    socks = []
    ports: list[int] = []
    # Pick a randomized starting cursor in 18000..29999 (below ip_local_port_range)
    base = 18000 + (_rnd.SystemRandom().randint(0, 11000))
    cand = base
    try:
        while len(ports) < count:
            # Try up to 2000 non-ephemeral ports first
            found = False
            for _ in range(2000):
                p = 18000 + ((cand - 18000) % 12000)
                cand += 1
                if p in _ALLOCATED_PORTS:
                    continue
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    s.bind((host, p))
                    ports.append(p)
                    _ALLOCATED_PORTS.add(p)
                    socks.append(s)
                    found = True
                    break
                except OSError:
                    s.close()
            if not found:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.bind((host, 0))
                p = int(s.getsockname()[1])
                ports.append(p)
                _ALLOCATED_PORTS.add(p)
                socks.append(s)
        return ports
    finally:
        for s in socks:
            s.close()


def wait_tcp(host: str, port: int, timeout_s: float, proc: subprocess.Popen | None, label: str) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{label} exited early with code {proc.returncode}")
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.15)
    raise TimeoutError(f"timed out waiting for {label} on {host}:{port}")


def wait_http_plain_ok(url: str, timeout_s: float, proc: subprocess.Popen | None, label: str) -> None:
    if not url.startswith("http://"):
        raise ValueError(f"wait_http_plain_ok only for loopback http://, got {url!r}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{label} exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if 200 <= resp.status < 500:
                    return
        except Exception:
            time.sleep(0.2)
    raise TimeoutError(f"timed out waiting for {label} at {url}")


def wait_https_pinned_ok(
    url: str,
    tls_sha256: bytes,
    timeout_s: float,
    proc: subprocess.Popen | None,
    label: str,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{label} exited early with code {proc.returncode}")
        try:
            code, doc = pinned_https_json(url, None, tls_sha256=tls_sha256, method="GET", timeout_s=2.0)
            if 200 <= code < 500:
                return doc
        except Exception:
            time.sleep(0.2)
    raise TimeoutError(f"timed out waiting for {label} at {url}")


@dataclass
class TrackedProcess:
    label: str
    role: str
    proc: subprocess.Popen
    log_path: Path
    status_url: str = ""


class SimCluster:
    """Manages the complete real syncer-side stack for a simulation scenario."""

    def __init__(
        self,
        *,
        work_dir: Path,
        shape_id: str,
        n_relays: int = 3,
        n_homes: int = 3,
        n_corpus_replicas: int = 1,
        n_fragments: int = 24,
        max_nodes: int = 2048,
        n_owners: int = 2,
        relay_workers: int = 64,
        dyn_max_concurrency: int = 32,
        syncer_threads: int = 4,
        syncer_tick_s: float = 0.5,
        router_family: bool = True,
        learner_tier: dict[str, Any] | None = None,
        update_guards: dict[str, Any] | None = None,
        attestation: dict[str, Any] | None = None,
        attestation_release_dir: Any = None,
        attestation_owner_config: dict[str, Any] | None = None,
        release_pins: dict[str, Any] | None = None,
        learner_protection: dict[str, Any] | None = None,
        ownership_epochs: dict[str, Any] | None = None,
        blocks_per_member: int = 8,
        owner_step_s: float = 0.25,
        evl_open_admission_identity_fallback: bool = False,
        grant_profile: bool = False,
        relay_blob_gc: bool = True,
        relay_max_bytes: int | None = None,
        grant_shards: int = 1,
        scale_profile: dict[str, Any] | None = None,
        native_kernels: Sequence[str] | None = None,
        control_store_fixture: dict[str, Any] | None = None,
        cpu_sets: dict[str, Sequence[int]] | None = None,
        host_plan: dict[str, Sequence[str]] | None = None,
        trunk_relay_ids: bool = False,
        trunk_signed_terms: bool = False,
        legacy_trunk_home_extra: dict[str, Any] | None = None,
        wan: dict[str, Any] | None = None,
        seed: int = 1337,
        etcd_bin: Path | None = None,
        pxp2p_bin: Path | None = None,
        python_bin: str | None = None,
    ) -> None:
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.shape_id = str(shape_id)
        # Sealed scale profile: every count and size below comes from the profile's formulas
        # (mesh/control/scale_profile.py); nothing is taken from the caller or the environment.
        self.scale_profile = None
        self.process_env_audit: dict[str, Any] = {}
        self.cpu_sets = {str(k): sorted(int(c) for c in v) for k, v in (cpu_sets or {}).items()}
        # Test fixture only (not a sealed run parameter): the address each trusted role instance
        # binds and is reached at, so that several loopback addresses can stand for several
        # hosts. Keys: relay, etcd, validator, gateway, canon (origin first, then replicas).
        # Absent (the default): every role on 127.0.0.1, exactly as before.
        self.host_plan = {str(k): [str(h) for h in v] for k, v in (host_plan or {}).items()}
        # Seal legacy_trunk_home.relay_ids (with dynamic_homes): the trunk lane names relays by key
        # (mesh.runtime.trunk_seats). Default False: the sealed block is exactly as before.
        self.trunk_relay_ids = bool(trunk_relay_ids)
        # Seal legacy_trunk_home.signed_terms (mesh.runtime.trunk_term_grant): lease terms are
        # validator-signed grants; one term signer process per validator is started before the homes.
        # Default False: the sealed block and the processes are exactly as before.
        self.trunk_signed_terms = bool(trunk_signed_terms)
        # Further keys a proof driver seals into legacy_trunk_home (for example the home's aggregate bounds,
        # the operator key that resumes a halted fragment). Default None: the sealed block is exactly as before.
        self.legacy_trunk_home_extra = dict(legacy_trunk_home_extra or {})
        self.term_signer_urls: list[str] = []
        self.relay_peer_hex: dict[int, str] = {}
        if scale_profile is not None:
            from mesh.control import scale_profile as _SP
            shell_bad = _SP.shell_environment_errors(os.environ)
            if shell_bad:
                raise RuntimeError(
                    "REFUSED_ENVIRONMENT_OVERRIDE: a sealed scale profile run may not start with "
                    f"governed variables in its environment: {shell_bad}"
                )
            self.scale_profile = _SP.derive(
                str(scale_profile["name"]), int(scale_profile["expected_learners"]),
                str(scale_profile.get("placement", _SP.PLACEMENT_SPEC_HOSTS)),
            )
            _sel = _SP.selected_blocks(self.scale_profile)
            n_relays = int(self.scale_profile["relays"])
            n_homes = int(self.scale_profile["trunk_homes"])
            n_corpus_replicas = int(self.scale_profile["corpus_replicas"])
            grant_shards = int(self.scale_profile["grant_shards"])
            relay_workers = int(self.scale_profile["relay_request_workers"])
            dyn_max_concurrency = int(self.scale_profile["relay_request_slots"])
            max_nodes = int(_sel["max_nodes"])
            learner_tier = dict(_sel["learner_tier"])
            update_guards = None if _sel["update_guards"] is None else dict(_sel["update_guards"])
        self.n_homes = max(1, int(n_homes))
        self.n_relays = max(self.n_homes, int(n_relays), 3)
        self.n_corpus_replicas = max(0, int(n_corpus_replicas))
        self.n_fragments = max(2, int(n_fragments))
        self.max_nodes = max(16, int(max_nodes))
        self.n_owners = max(1, int(n_owners))
        self.owner_step_s = max(0.05, float(owner_step_s))
        self.relay_workers = max(12, int(relay_workers))
        self.dyn_max_concurrency = max(8, int(dyn_max_concurrency))
        self.syncer_threads = max(1, int(syncer_threads))
        self.syncer_tick_s = max(0.1, float(syncer_tick_s))
        self.router_family = bool(router_family)
        self.learner_tier = None if learner_tier is None else dict(learner_tier)
        self.update_guards = None if update_guards is None else dict(update_guards)
        # sealed attestation of learners (the run object's ``attestation`` block), None = not sealed, as before;
        # the directory of signed releases the kit's validator signers verify against
        self.attestation = None if attestation is None else dict(attestation)
        self.attestation_release_dir = attestation_release_dir
        # the attestation config the kit's own owner processes attest with (the operator's machines)
        self.attestation_owner_config = None if attestation_owner_config is None else dict(attestation_owner_config)
        # sealed release pins and learner protection (trust integration), None = not sealed, as before
        self.release_pins = None if release_pins is None else dict(release_pins)
        self.learner_protection = None if learner_protection is None else dict(learner_protection)
        # sealed ownership epochs (the run object's ``ownership_epochs`` block), None = not sealed, as before
        self.ownership_epochs = None if ownership_epochs is None else dict(ownership_epochs)
        self.native_kernels = tuple(native_kernels or ())
        # Host fixture of the three one-host control store voters (not a sealed run parameter):
        # raft heartbeat and election timeout in ms, and the Go memory limit of each voter.
        # Absent keys keep what the simulator always used (50 ms, 500 ms, 1024MiB).
        self.control_store_fixture = dict(control_store_fixture or {})
        from mesh.control import scale_profile as _SP_sr
        self._store_recovery_variant = bool(scale_profile and str(scale_profile.get("name")) in _SP_sr.STORE_RECOVERY_PROFILES)
        self.blocks_per_member = max(8, int(blocks_per_member))
        self.evl_open_admission_identity_fallback = bool(evl_open_admission_identity_fallback)
        self.grant_profile = bool(grant_profile)
        self.relay_blob_gc = bool(relay_blob_gc)
        self.relay_max_bytes = None if relay_max_bytes is None else int(relay_max_bytes)
        self.grant_shards = max(1, int(grant_shards))
        self.seed = int(seed)
        self.etcd_bin = etcd_bin or find_etcd_bin()
        self.pxp2p_bin = pxp2p_bin or find_pxp2p_bin()
        self.python_bin = python_bin or sys.executable

        self.processes: list[TrackedProcess] = []
        self.boot_restarts: list[dict] = []
        self._log_fhs: list[Any] = []
        self._pids_path = self.work_dir / "pids.json"
        self._etcd_store: EtcdControlStore | None = None

        # Populated during start()
        self.run_dir: Path = self.work_dir / "run"
        self.trust_dir: Path = self.work_dir / "trust"
        self.genesis_dir: Path = self.work_dir / "trunk_genesis"
        self.etcd_endpoints: list[str] = []
        self.etcd_cluster_id: str = ""
        self.relay_backbone_eps: list[str] = []
        self.relay_discovery_ports: list[int] = []
        self.home_status_urls: list[str] = []
        self.home_pubkeys: dict[str, bytes] = {}
        self.canon_urls: list[str] = []
        self.admission_url: str = ""
        self.admission_tls_sha256: bytes = b""
        self.validator_urls: list[str] = []
        self.owner_composers: list[int] = []
        self.owner_node_ids: list[int] = []
        self.owner_result_files: list[Path] = []
        self.owner_procs: list[TrackedProcess] = []
        self.env_audit: dict[str, Any] = {}
        self.bootstrap_multiaddr: str = ""
        self.sidecar_ctl: str = ""
        self.package_digest: bytes = hashlib.sha256(b"synthetic-sim-package-v1").digest()
        self.run_object: dict[str, Any] = {}
        self.binding: dict[str, Any] = {}
        self.run_epoch: int = 0
        self._home_control_token: str = os.urandom(16).hex()
        self.grpc_tls_ca_path: Path | None = None
        self.grpc_tls_ca_sha256: str = ""
        self._grpc_relay_certs: dict[int, dict[str, str]] = {}
        # Test fixture only (not a sealed run parameter): regions with a delay on every link between sites
        # (ops/launch/fine3/wan_shim). Absent (the default): no object, no proxy, every path as before.
        self.wan = None
        if wan:
            from ops.launch.fine3.wan_shim import plan as _wan_plan
            self.wan = _wan_plan.WanPlan(
                str(wan.get("regions", "")), self.work_dir, seed=self.seed, python_bin=self.python_bin,
                proxy_cores=_wan_plan.parse_cores(str(wan.get("proxy_cores", ""))),
                host_cores=[_wan_plan.parse_cores(x) for x in str(wan.get("host_cores", "")).split(";") if x.strip()],
                role_pins=bool(wan.get("role_pins")), n_relays=self.n_relays)

    def _host(self, role: str, idx: int = 0) -> str:
        hosts = self.host_plan.get(role) or ()
        return hosts[idx] if idx < len(hosts) else "127.0.0.1"

    def grpc_tls_client_env(self) -> dict[str, str]:
        if not self.grpc_tls_ca_path:
            return {}
        return {
            "MESH_GRPC_TLS": "1",
            "MESH_GRPC_TLS_CA": str(self.grpc_tls_ca_path),
            "MESH_GRPC_TLS_RUN_GENESIS_ID": str(self.binding.get("run_genesis_id", "")),
        }

    def _record_pid(self, tp: TrackedProcess) -> None:
        self.processes.append(tp)
        rows = [
            {"label": p.label, "role": p.role, "pid": int(p.proc.pid), "log": str(p.log_path)}
            for p in self.processes
        ]
        self._pids_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    def _start_term_signers(self) -> None:
        """One term signer per validator, each its own process with that validator's seed only: the
        operator's genesis floor file first ("nothing was granted yet"), then the listener, which
        announces its address in the control store (a home is given no validator address)."""
        ro_path = self.run_dir / "run-object.cbor"
        keys_dir = self.work_dir / "keys"
        for vid in sorted(self._validator_seeds):
            state = self.work_dir / "term_signers" / vid / "terms.json"
            state.parent.mkdir(parents=True, exist_ok=True)
            if not state.exists():
                subprocess.run([self.python_bin, "-m", "mesh.runtime.trunk_term_grant", "floor", "--run-object",
                                str(ro_path), "--state", str(state), "--term", "0"], check=True, cwd=str(REPO_ROOT),
                               timeout=120)
            tp = self._spawn(
                f"term-signer-{vid}", "term_signer",
                [self.python_bin, "-u", "-m", "mesh.runtime.trunk_term_grant", "serve", "--run-object", str(ro_path),
                 "--validator-id", vid, "--seed-file", str(keys_dir / f"{vid}.seed"), "--state", str(state),
                 "--etcd-endpoints", ",".join(self.etcd_endpoints), "--etcd-cluster-id", str(self.etcd_cluster_id)],
            )
            deadline = time.monotonic() + 60.0
            url = ""
            while time.monotonic() < deadline and not url:
                if tp.proc.poll() is not None:
                    raise RuntimeError(f"term signer {vid} exited: {tp.log_path.read_text(errors='replace')[-800:]}")
                for line in tp.log_path.read_text(errors="replace").splitlines():
                    if line.startswith("URL "):
                        url = line.split()[1]
                time.sleep(0.2)
            if not url:
                raise RuntimeError(f"term signer {vid} did not announce its address")
            self.term_signer_urls.append(url)

    def _spawn(
        self,
        label: str,
        role: str,
        argv: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        status_url: str = "",
    ) -> TrackedProcess:
        log_path = self.work_dir / "logs" / f"{label}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = log_path.open("wb")
        self._log_fhs.append(fh)
        full_env = dict(os.environ)
        if self.scale_profile is not None:
            from mesh.control import scale_profile as _SP
            full_env = _SP.scrub_inherited(full_env)
        full_env["PYTHONPATH"] = str(REPO_ROOT) + (":" + full_env["PYTHONPATH"] if full_env.get("PYTHONPATH") else "")
        full_env["PYTHONDONTWRITEBYTECODE"] = "1"
        full_env["MESH_HOST_MEMORY_RECLAIM"] = "0"
        if label in str(self.control_store_fixture.get("stack_dump_labels") or "").split(",") and argv and argv[0] == self.python_bin:
            # Diagnosis fixture (--stack-dump-labels): the interpreter writes every thread's stack to the
            # process's log when it is ended with SIGABRT (the driver does that once, at a chosen second).
            argv = [argv[0], "-X", "faulthandler", *argv[1:]]
        if label in str(self.control_store_fixture.get("stack_sample_labels") or "").split(",") and argv and argv[0] == self.python_bin:
            # Diagnosis fixture (--stack-sample-labels): the program runs under mesh.sim.stack_sampler, which writes
            # the stacks of ALL its threads 40 times, a quarter second apart, once the driver makes the trigger file.
            argv = [argv[0], "-u", "-m", "mesh.sim.stack_sampler", str(self.work_dir / "logs" / f"stack_samples_{label}.txt"),
                    "40", "0.25", "--", *argv[1:]]
        if self.wan is not None:
            argv, env = self.wan.adapt(self, label, role, argv, env, self.etcd_endpoints)
        if env:
            full_env.update(env)
        # A trusted process of a run with a version 3 genesis takes the root key from OUTSIDE the work tree (the
        # work directory's own trust/root.pub is not read as a pin). The simulator made this run's root key
        # itself and hands it to every process it starts, as the hardware driver does for its own.
        _root_hex = getattr(self, "_root_pub_hex", None)
        if _root_hex:
            full_env["MESH_ROOT_PUBKEY_HEX"] = str(_root_hex)
        if self.scale_profile is not None:
            self._audit_process_env(label, role, full_env, env or {}, argv)
        cpus = self.cpu_sets.get("load" if role == "learner_worker" else "services")
        if self.wan is not None:
            cpus = self.wan.cpus_for(label, role) or cpus
        preexec = (lambda _c=tuple(cpus): os.sched_setaffinity(0, _c)) if cpus and hasattr(os, "sched_setaffinity") else None
        proc = subprocess.Popen(
            list(argv),
            env=full_env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=preexec,
        )
        tp = TrackedProcess(label=label, role=role, proc=proc, log_path=log_path, status_url=status_url)
        self._record_pid(tp)
        return tp

    def _audit_process_env(self, label: str, role: str, full_env: dict[str, str], launcher_env: dict[str, str],
                           argv: Sequence[str] = ()) -> None:
        """Record every governed variable a process starts with, by class, and refuse any the
        launcher did not set itself (nothing may arrive from the caller's shell)."""
        from mesh.control import scale_profile as _SP

        ro = self.run_object if self.run_object else {_SP.BLOCK_KEY: self.scale_profile}
        sealed_role = {"relay": "relay", "trunk_home": "trunk_home"}.get(role, role)
        consts = {k: v for k, v in launcher_env.items() if _SP.is_governed(k)}
        doc = _SP.classify_process_env(ro, sealed_role, full_env, launcher_constants=consts)
        # The command line and the non-secret governed values are what a per-host service
        # definition for this role would carry; values of path-like names are host-local.
        _secret = ("TOKEN", "SECRET", "SEED")
        doc["allow_listed_values"] = {
            k: ("<redacted>" if any(t in k for t in _secret) else str(full_env[k])) for k in doc["allow_listed"]
        }
        self.process_env_audit[label] = {"role": role, "argv": [str(a) for a in argv], **doc}
        if doc["unexplained"]:
            raise RuntimeError(
                f"REFUSED_ENVIRONMENT_OVERRIDE: {label} would start with unexplained governed variables: {doc['unexplained']}"
            )
        (self.work_dir / "process_env_audit.json").write_text(
            json.dumps(self.process_env_audit, indent=2, sort_keys=True), encoding="utf-8"
        )

    def _build_canon_corpus_fixture(self) -> dict[str, Any]:
        """Build a small authentic canon_blocks:1 fixture + sealed val files (reusing fine3 kit)."""
        from ops.launch.fine3.run_canon_cpu_acceptance import build_real_canon_fixture

        canon_root = self.work_dir / "canon_corpus"
        val_dir = self.work_dir / "canon_val"
        fx = build_real_canon_fixture(
            canon_root,
            val_dir,
            blocks_per_member=self.blocks_per_member,
            tokens_per_block=32768,
            val_mix_windows=4,
            val_primary_windows=4,
            seed=self.seed,
        )
        mix_path = self.work_dir / "mix_weights.json"
        mix_path.write_text(
            json.dumps({"fwhq_sel": 0.5, "stackv3_hyg": 0.3, "owm": 0.2}, indent=2),
            encoding="utf-8",
        )
        cidx_dir = self.work_dir / "cidx_cache"
        cidx_dir.mkdir(parents=True, exist_ok=True)
        return {
            "canon_root": canon_root,
            "val_dir": val_dir,
            "mix_weights": mix_path,
            "cidx_cache_dir": cidx_dir,
            "fixture": fx,
        }

    def _run_zero_learner_ceremony(self, etcd_info: dict[str, Any], corpus_fx: dict[str, Any]) -> None:
        """Run the real offline ceremony sealing ONLY run parameters & validator_quorum (ZERO learners!)."""
        from ops.launch.fine3.launch_common import (
            _install_control_key,
            _install_trust,
            _sign_returned,
            _state_paging_v4,
        )
        from mesh.control import credential_validity as CV
        from mesh.data.canon_schedule import build_stage_manifest
        from mesh.data.canon_server import generate_self_signed_tls
        from mesh.data.canon_trust import (
            build_run_canon_policy,
            sign_canon_manifest,
            sign_mix_weights,
        )
        from mesh.identity.keys import _atomic_write as _id_write
        from mesh.node_supervisor.node_key import encode_libp2p_private as _enc_nk
        from ops.fleet.artifacts.layout import STAGE1_LIMITS, STAGE1_TIMING

        keys_dir = self.work_dir / "keys"
        keys_dir.mkdir(parents=True, exist_ok=True)
        seeds: dict[str, bytes] = {}
        for role in ("root", "control-service", "operator", "qualifier"):
            sk = SigningKey.generate()
            seeds[role] = bytes(sk)
            (keys_dir / f"{role}.seed").write_bytes(bytes(sk))
            (keys_dir / f"{role}.pub").write_bytes(bytes(sk.verify_key))

        # 3-validator quorum (threshold 2) — sealed in RunObject; ZERO participant identities!
        val_seeds: dict[str, bytes] = {}
        val_entries: list[dict[str, Any]] = []
        for i in range(3):
            vid = f"validator-{i}"
            sk = SigningKey.generate()
            val_seeds[vid] = bytes(sk)
            (keys_dir / f"{vid}.seed").write_bytes(bytes(sk))
            val_entries.append({"validator_id": vid, "pubkey": bytes(sk.verify_key).hex()})
        self._validator_seeds = val_seeds
        self._control_seed = seeds["control-service"]
        validator_quorum = {"v": 1, "threshold": 2, "validators": val_entries}

        # Allocate ports for R relays (backbone + discovery) and canon servers
        relay_ports = alloc_ports(self.n_relays * 2)
        backbone_ports = relay_ports[: self.n_relays]
        discovery_ports = relay_ports[self.n_relays :]
        self.relay_backbone_eps = [f"{self._host('relay', i)}:{p}" for i, p in enumerate(backbone_ports)]
        self.relay_discovery_ports = discovery_ports

        canon_ports = alloc_ports(1 + self.n_corpus_replicas)
        origin_port = canon_ports[0]
        replica_ports = canon_ports[1:]
        self._origin_port = origin_port
        self._replica_ports = replica_ports
        block_urls = ([f"https://{self._host('canon', 1 + i)}:{p}" for i, p in enumerate(replica_ports)]
                      + [f"https://{self._host('canon', 0)}:{origin_port}"])
        self.canon_urls = list(block_urls)
        self._wan_register({f"relay-{i}": p for i, p in enumerate(backbone_ports)}, "relay")
        self._wan_register({f"relaydisc-{i}": p for i, p in enumerate(discovery_ports)}, "relay")
        self._wan_register({"canon-origin": origin_port}, "corpus")
        self._wan_register({f"canon-replica-{i}": p for i, p in enumerate(replica_ports)}, "corpus_replica")

        # Relay keys & volumes (exact match with launch_common.py)
        relays_spec = []
        relay_seeds: dict[str, bytes] = {}
        for idx in range(self.n_relays):
            rvol = self.work_dir / "volumes" / f"relay-{idx}"
            (rvol / "blobs").mkdir(parents=True, exist_ok=True)
            node_sk = SigningKey.generate()
            node_seed = bytes(node_sk)
            node_pub = bytes(node_sk.verify_key)
            relay_seeds[f"node-{idx}"] = node_seed
            peer = ids.peer_id(node_pub)
            self.relay_peer_hex[idx] = bytes(peer).hex()
            _id_write(rvol / "node.key", _enc_nk(node_seed))
            _id_write(rvol / "node.seq", cbor.encode({"peer_id": peer, "last_seq": 1}))
            _id_write(rvol / "launch_generation", b"1")
            _id_write(rvol / "join.seq", cbor.encode({"peer_id": peer, "sequences": {}}))
            is_voter = idx < len(etcd_info["nodes"])
            if is_voter:
                _install_control_key(rvol, seeds["control-service"])
            entry: dict[str, Any] = {
                "node_pubkey": node_pub.hex(),
                "region": f"r{idx}",
                "capacity_class": "spark-gb10-128" if idx % 2 == 0 else "m5max-128",
                "voter": is_voter,
                "capacity_slots": max(8, self.max_nodes // max(1, self.n_relays)),
                "capacity_bps": 10_000_000_000,
                "multiaddrs": [
                    f"/ip4/{self._host('relay', idx)}/tcp/{discovery_ports[idx]}",
                    f"/ip4/{self._host('relay', idx)}/tcp/{backbone_ports[idx]}",
                ],
                "public_endpoints": [
                    {
                        "family": "public",
                        "service": "discovery",
                        "transport": "tcp",
                        "multiaddr": f"/ip4/{self._host('relay', idx)}/tcp/{discovery_ports[idx]}",
                    },
                    {
                        "family": "public",
                        "service": "bulk",
                        "transport": "tcp",
                        "multiaddr": f"/ip4/{self._host('relay', idx)}/tcp/{backbone_ports[idx]}",
                    },
                ],
                "discovery_port": discovery_ports[idx],
                "node_volume": str(rvol),
                "package_digest": self.package_digest.hex(),
            }
            if is_voter:
                node = etcd_info["nodes"][idx]
                entry["peer_urls"] = [node["peer"]]
                entry["client_urls"] = [node["client"]]
                entry["etcd_endpoints"] = [{
                    "family": "public",
                    "service": "etcd",
                    "transport": "tcp",
                    "multiaddr": f"/ip4/{self._host('etcd', idx)}/tcp/{etcd_info['client_ports'][idx]}",
                }]
            relays_spec.append(entry)

        # Unique run binding
        run_id = os.urandom(16).hex()
        lineage_id = os.urandom(16).hex()
        run_genesis_id = os.urandom(16).hex()
        binding = {"run_genesis_id": run_genesis_id, "run_id": run_id, "lineage_id": lineage_id}
        self.binding = binding

        # Run-bound gRPC TLS PKI (mesh.runtime.backbone.tls) for all relays, homes, owners & learners
        from mesh.runtime.backbone import tls as _bb_tls

        grpc_tls_dir = self.work_dir / "grpc_tls"
        ca_info = _bb_tls.generate_run_ca(
            grpc_tls_dir / "ca",
            run_genesis_id=bytes.fromhex(run_genesis_id),
        )
        self.grpc_tls_ca_path = Path(ca_info["ca_cert_path"])
        self.grpc_tls_ca_sha256 = str(ca_info["ca_sha256_hex"])
        self._grpc_relay_certs = {}
        for r_idx in range(self.n_relays):
            self._grpc_relay_certs[r_idx] = _bb_tls.issue_run_cert(
                grpc_tls_dir / "certs",
                name=f"relay-{r_idx}",
                role="relay",
                run_genesis_id=bytes.fromhex(run_genesis_id),
                ca_cert_path=ca_info["ca_cert_path"],
                ca_key_path=ca_info["ca_key_path"],
                san_ips=tuple(dict.fromkeys(("127.0.0.1", self._host("relay", r_idx)))),
                san_dns=("localhost",),
            )

        # Sharded trunk home map across T homes (co-located on relays 0..T-1)
        # sealed dedicated control relay placement: relays 0..2 are the voters and seat no home
        from mesh.control import scale_profile as _sp_cv
        self.control_relays = (_sp_cv.CONTROL_RELAYS_DEDICATED if self.scale_profile is not None and str(
            self.scale_profile.get("placement")) == _sp_cv.PLACEMENT_SPEC_HOSTS_CONTROL_RELAYS else 0)
        home_eps = self.relay_backbone_eps[self.control_relays: self.control_relays + self.n_homes]
        home_map_dict = {p: home_eps[p % self.n_homes] for p in range(self.n_fragments)}
        home_map_str = ",".join(f"{p}={home_map_dict[p]}" for p in range(self.n_fragments))
        relays_env_str = ",".join(f"r{i}={self.relay_backbone_eps[i]}" for i in range(self.n_relays))

        # Generate home Ed25519 keys & trunk_auth.json with EMPTY admitted_nodes!
        home_keys_dir = self.work_dir / "trunk_home_keys"
        home_keys_dir.mkdir(parents=True, exist_ok=True)
        home_pubkeys_hex: dict[str, str] = {}
        self.home_pubkeys = {}
        for i in range(self.n_homes):
            hid = str(100 + i)
            _seed, pub = write_ed25519_keypair(home_keys_dir / f"home-{i}.key")
            home_pubkeys_hex[hid] = pub.hex()
            self.home_pubkeys[hid] = pub

        ctrl_pub = bytes(SigningKey(seeds["control-service"]).verify_key)
        root_pub = bytes(SigningKey(seeds["root"]).verify_key)
        auth_path = self.work_dir / "trunk_auth.json"
        auth_doc = {
            "v": 1,
            "run_id": run_id,
            "control_service_pubkey_hex": ctrl_pub.hex(),
            "admitted_nodes": {},  # ZERO pre-sealed participant identities!
            "home_pubkeys": home_pubkeys_hex,
        }
        auth_path.write_text(json.dumps(auth_doc, indent=2, sort_keys=True), encoding="utf-8")

        # Empty roster.json (ZERO pre-sealed participant identities; homes use auto_learners=1!)
        roster_path = self.work_dir / "trunk_roster.json"
        roster_path.write_text(json.dumps({"roster_epoch": 0, "members": {}}, indent=2), encoding="utf-8")

        # Write streaming trunk genesis for configured shape
        hm_doc = home_map_document(self.run_epoch, env={"MESH_TRUNK_RELAYS": relays_env_str, "MESH_TRUNK_HOME_MAP": home_map_str})
        gen_info = write_synthetic_genesis(
            self.genesis_dir,
            shape_id=self.shape_id,
            run_id=run_id,
            run_epoch=self.run_epoch,
            n_fragments=self.n_fragments,
            H=24,
            router_family=self.router_family,
            seed=self.seed,
            home_map_doc=hm_doc,
        )
        genesis_sha256 = str(gen_info["genesis_sha256"])

        # Build authentic canon stage manifest & TLS certs (matching launch_common.py)
        now_ms = int(time.time_ns() // 1_000_000)
        cred_validity = dict(CV.PRODUCTION_DEFAULTS)
        cert_nb, cert_na = CV.window_for(now_ms, cred_validity, "cert_ttl_ms")
        role_nb, role_na = CV.window_for(now_ms, cred_validity, "role_ttl_ms")

        canon_stage = self.work_dir / "canon_stage"
        canon_stage.mkdir(parents=True, exist_ok=True)
        val_dir = Path(corpus_fx["val_dir"])
        val_contracts = {}
        for sidecar in sorted(val_dir.glob("*.u32.bin.json")):
            vname = sidecar.name[: -len(".u32.bin.json")]
            raw_side = sidecar.read_bytes()
            row = json.loads(raw_side.decode("utf-8"))
            row.setdefault("sidecar_sha256", hashlib.sha256(raw_side).hexdigest())
            val_contracts[vname] = row

        stage_tokens_target = max(10_000_000, self.blocks_per_member * 3 * 32768 * 4)
        mw_map = json.loads(Path(corpus_fx["mix_weights"]).read_text(encoding="utf-8"))
        signed_mix = sign_mix_weights(
            mw_map,
            binding=binding,
            stage="S1",
            stage_tokens=stage_tokens_target,
            seed=seeds["control-service"],
        )
        signed_mix_path = canon_stage / "canon-mix-weights.cbor"
        signed_mix_path.write_bytes(signed_mix)

        manifest_obj = build_stage_manifest(
            Path(corpus_fx["canon_root"]),
            stage="S1",
            target_stage_tokens=stage_tokens_target,
            val_contracts=val_contracts,
            seal_block_merkle=True,
            merkle_cache_dir=Path(corpus_fx["cidx_cache_dir"]),
            allow_planned_late_reservation=False,
            signed_mix_weights_env=signed_mix,
            control_pubkey=ctrl_pub,
            expected_binding=binding,
        )
        signed_manifest_env = sign_canon_manifest(manifest_obj, binding=binding, seed=seeds["control-service"])
        canon_man_path = canon_stage / "canon-manifest.cbor"
        canon_man_path.write_bytes(signed_manifest_env)
        bound_manifest_obj = json.loads(
            cbor.decode(cbor.decode(signed_manifest_env)["body"])["manifest_json"].decode("utf-8")
        )
        canon_man_json_path = canon_stage / "canon-manifest.json"
        canon_man_json_path.write_text(json.dumps(bound_manifest_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        tls_cert, tls_key, tls_sha256 = generate_self_signed_tls(
            self.work_dir / "canon_tls",
            san_ips=tuple(dict.fromkeys(("127.0.0.1", *(self._host("canon", i) for i in range(1 + self.n_corpus_replicas))))))
        self._canon_tls_cert = tls_cert
        self._canon_tls_key = tls_key
        self._canon_tls_sha256 = tls_sha256
        self._canon_man_path = canon_man_path
        self._canon_man_json_path = canon_man_json_path
        self._root_pub_hex = root_pub.hex()
        self._control_pub_file = keys_dir / "control-service.pub"

        canon_policy_kwargs: dict[str, Any] = dict(
            signed_manifest_env=signed_manifest_env,
            manifest=bound_manifest_obj,
            block_server_urls=block_urls,
            server_tls_sha256=tls_sha256,
            blocks_per_grant=4,
            eval_every_steps=1000,
            eval_windows_per_node=4,
            corrupt_quarantine_threshold=2,
        )
        if self.grant_shards > 1:
            import inspect as _inspect
            if "grant_shards" not in _inspect.signature(build_run_canon_policy).parameters:
                raise ValueError(
                    f"--grant-shards={self.grant_shards} requested, but build_run_canon_policy on this branch does not support grant_shards"
                )
            canon_policy_kwargs["grant_shards"] = int(self.grant_shards)
        policy_map = build_run_canon_policy(**canon_policy_kwargs)
        policy_json = dict(policy_map)
        for bf in (
            "manifest_cid", "manifest_digest", "manifest_merkle_root",
            "tokenizer_sha256", "server_tls_sha256", "mix_weights_cid", "mix_weights_sha256",
        ):
            if bf in policy_json:
                policy_json[bf] = policy_json[bf].hex()
        if self.scale_profile is not None:
            from mesh.control import scale_profile as _SP
            _rt = _SP.selected_blocks(self.scale_profile)["canon_corpus"]["grant_runtime"]
            if _rt is not None:
                policy_json["grant_runtime"] = dict(_rt)
        policy_json["val_digests"] = [
            {**vr, "sha256": vr["sha256"].hex(), "sidecar_sha256": vr["sidecar_sha256"].hex()}
            for vr in policy_map["val_digests"]
        ]
        canon_info = {
            "canon_root": str(corpus_fx["canon_root"]),
            "manifest_json_path": str(canon_man_json_path),
            "signed_manifest_path": str(canon_man_path),
            "signed_mix_weights_path": str(signed_mix_path),
            "val_dir": str(val_dir),
            "cidx_cache_dir": str(corpus_fx["cidx_cache_dir"]),
            "tls_cert": str(tls_cert),
            "tls_key": str(tls_key),
            "tls_sha256": tls_sha256.hex(),
            "block_server_urls": block_urls,
            "policy": policy_json,
        }
        source_digest_hex = str(bound_manifest_obj["manifest_sha256"])

        lth_policy = lambda_profile_policy(
            run_id=run_id,
            relays=self.relay_backbone_eps,
            profile="eight-bee-successor-v4",
            home_map=home_map_str,
            home_pubkeys=home_pubkeys_hex,
            genesis_sha256=genesis_sha256,
            expert_lane=True,
            auth_mode="fleet_ed25519",
            install_mode="safe_point_journaled",
            checkpoint_every_steps=0,
            checkpoint_every_tokens=0,
            checkpoint_every_seconds=0,
            checkpoint_min_free_gib=1,
            small_fleet_cohort=True,
            run_epoch=self.run_epoch,
        )
        # Seal the trunk lane dynamic-fleet scale flags directly into RunObject (no env overrides)
        lth_policy.update({
            "dynamic_roster": True,
            "live_roster_rounds": True,
            "fold_at_intake": True,
            "paged_ingest": True,
            "compact_record_stats": True,
            # The homes are started with MESH_TRUNK_TICK_S below; since the launch policy merge a duration
            # variable in a home's environment must be sealed (trunk_authority.verify_env_against_sealed_policy),
            # so the same value is sealed here. Without it no simulator cluster starts.
            "tick_s": str(float(self.syncer_tick_s)),
        })
        # What every new run seals by default (the launch tool's finalize applies the same table): without it
        # a simulator run used the library arithmetic of the outer step while real runs seal the fixed-order one.
        from mesh.control.trunk_authority import seal_new_run_defaults
        seal_new_run_defaults(lth_policy)
        if self.trunk_signed_terms:
            lth_policy["signed_terms"] = True
        if self.trunk_relay_ids:
            lth_policy.update({
                "dynamic_homes": True,
                "relay_ids": {self.relay_backbone_eps[i]: self.relay_peer_hex[i] for i in range(self.n_relays)},
            })
        if self.legacy_trunk_home_extra:
            lth_policy.update(self.legacy_trunk_home_extra)
        if self._store_recovery_variant and "halt_resume_pubkey" not in lth_policy:
            # The run's ONE operator key (as finalize's --trunk-halt-resume-pubkey generate): its public half is
            # sealed; the seed is a file only the driver's operator step reads (no trusted process is given it).
            from nacl.signing import SigningKey as _OpKey
            _op = _OpKey.generate()
            _op_path = self.work_dir / "operator" / "operator.seed"
            _op_path.parent.mkdir(parents=True, exist_ok=True)
            _op_path.write_bytes(bytes(_op))
            os.chmod(_op_path, 0o600)
            lth_policy["halt_resume_pubkey"] = bytes(_op.verify_key).hex()

        geom = shape_geometry(self.shape_id)
        all_seeds = dict(seeds)
        all_seeds.update(relay_seeds)

        spec: dict[str, Any] = {
            **binding,
            "cluster_id": os.urandom(16).hex(),
            "execution_profile": "production",
            "shape": self.shape_id,
            "optimized_recipe": True,
            "ordered_reductions": False,
            "geometry": geom,
            "state_paging": _state_paging_v4(512 << 20),
            "rank_count": 1,
            "m_min": 1,
            "reserve": 1,
            "max_nodes": self.max_nodes,
            "created_unix_ms": 1,
            "now_ms": now_ms,
            "root_pubkey": root_pub.hex(),
            "control_service_pubkey": ctrl_pub.hex(),
            "operator_pubkey": bytes(SigningKey(seeds["operator"]).verify_key).hex(),
            "operator_id": "sim-operator",
            "etcd_cluster_id": etcd_info["cluster_id_hex"],
            "cert_not_before_unix_ms": cert_nb,
            "cert_not_after_unix_ms": cert_na,
            "role_not_before_unix_ms": role_nb,
            "role_not_after_unix_ms": role_na,
            "peer_time_unix_ms": now_ms,
            "peer_expiry_unix_ms": now_ms + 595_000,
            "relays": relays_spec,
            "packages": [{"digest": self.package_digest.hex(), "valid_from_token": 0}],
            "source_digest": source_digest_hex,
            "genesis_seed": os.urandom(32).hex(),
            "allowed_capacity_classes": ["m5max-128", "spark-gb10-128"],
            "admission_source": {
                "prefixes": [{"prefix": "127.0.0.0/8" if self.host_plan else "127.0.0.1/32", "asn": "64512"}],
                "prefix_bound": 8,
                "cache_bound": 64,
                "rate_per_s": max(64, self.max_nodes),
                "burst": max(64, self.max_nodes),
                "max_buckets": 64,
                "queue_bound": max(128, self.max_nodes),
                "capacity": max(64, self.max_nodes),
                "service_time_ms": 20,
            },
            # --sealed-t-hb-max-ms (absent: the stage-1 layout's value): the oldest head a heartbeat may be
            # checked against, sealed in this run's timing.
            "timing": {**dict(STAGE1_TIMING),
                       **({"T_hb_max": int(self.control_store_fixture["sealed_t_hb_max_ms"])}
                          if self.control_store_fixture.get("sealed_t_hb_max_ms") else {})},
            "limits": {
                **dict(STAGE1_LIMITS),
                "rpc_query_deadline_ms": 15000,
                # --sealed-rpc-submit-deadline-ms (absent: the stage-1 layout's 5000): what a relay gives a grant
                # request it forwards to the shard's leader (dyn_handlers/g.py), sealed in this run's limits
                **({"rpc_submit_deadline_ms": int(self.control_store_fixture["sealed_rpc_submit_deadline_ms"])}
                   if self.control_store_fixture.get("sealed_rpc_submit_deadline_ms") else {}),
                "grant_target_s": 60,
            },
            "class_policies": {
                "spark-gb10-128": {
                    "measured_tokens_per_s": 131072,
                    "min_vram_bytes": 1 << 30,
                    "min_tokens_per_s": 1024,
                    "microbatch_tokens": 4096,
                    "accumulation": 1,
                    "block_cap_1x": 0,
                    "block_cap_2x": 0,
                    "grant_token_cap": 131072 * 60,
                    "owner_eligible": False,
                    "execution_recipe_id": "spark-gb10-flex-v1",
                },
                "m5max-128": {
                    "measured_tokens_per_s": 65536,
                    "min_vram_bytes": 1 << 30,
                    "min_tokens_per_s": 512,
                    "microbatch_tokens": 4096,
                    "accumulation": 1,
                    "block_cap_1x": 0,
                    "block_cap_2x": 0,
                    "grant_token_cap": 65536 * 60,
                    "owner_eligible": False,
                },
            },
            "corpus": {
                "seq_len": PRODUCTION_SEQ_LEN,
                "tile_tokens": 65536,
                "part_tokens": 65536,
                "members": [],
            },
            "data_source": S.DATA_SOURCE_CANON_SERVER,
            "canon_corpus": canon_info,
            "trunk_authority": S.TRUNK_AUTHORITY_LEGACY_HOME,
            "legacy_trunk_home": lth_policy,
            "native_input_completion": {"v": 1, "mode": "sealed-input-only-v1"},
            "credential_validity": cred_validity,
            "validator_quorum": validator_quorum,
            "open_admission": {
                "v": 1,
                "enabled": True,
                "default_record_ttl_ms": 86_400_000,
                "max_record_ttl_ms": 7 * 86_400_000,
                "require_attestation": False,
                "attestation_allowlist_mode": "validator_signed",
                "max_nodes": self.max_nodes,
                "class_limits": {
                    "spark-gb10-128": self.max_nodes,
                    "m5max-128": self.max_nodes,
                },
                "allow_zero_learners": True,
            },
            "attachment": {"blob_dir": str(self.work_dir / "blobs"), "pxp2p_bin": str(self.pxp2p_bin)},
        }
        from mesh.control import production_policy as _PP
        _PP.mark_proof_run(spec)
        if self.learner_tier is not None:
            spec["learner_tier"] = dict(self.learner_tier)
            if self.learner_tier.get("enabled") and self.learner_tier.get("allow_zero_learners"):
                spec["m_min"] = 0
        if self.update_guards is not None:
            spec["update_guards"] = dict(self.update_guards)
        if self.release_pins is not None:
            spec["release_pins"] = dict(self.release_pins)
        if self.learner_protection is not None:
            spec["learner_protection"] = dict(self.learner_protection)
        if self.attestation is not None:
            from mesh.control import attestation as _ATT
            spec["attestation"] = _ATT.policy_to_template(self.attestation)     # the spec is written as JSON
        if self.ownership_epochs is not None:
            spec["ownership_epochs"] = dict(self.ownership_epochs)
        if self.scale_profile is not None:
            from mesh.control import scale_profile as _SP
            _SP.apply_to_spec(spec, str(self.scale_profile["name"]), int(self.scale_profile["expected_learners"]),
                              str(self.scale_profile["placement"]))
            if self._store_recovery_variant and self.control_store_fixture.get("store_standby_peer_url"):
                # the standby's peer address is the run's own (a host fixture here), sealed beside the profile's values
                spec["relay_tier_policy"]["store_recovery"]["standby_peer_urls"] = [
                    str(self.control_store_fixture["store_standby_peer_url"])]

        if self.native_kernels:
            # Sealed native kernels: the hash of the tree's one library goes into the run object.
            from mesh.control import native_seal as _NS
            _NS.apply_to_spec(spec, self.native_kernels)

        spec_path = self.work_dir / "spec.json"
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

        ceremony_work = self.work_dir / "ceremony"
        if ceremony_work.exists():
            shutil.rmtree(ceremony_work)
        if self.run_dir.exists():
            shutil.rmtree(self.run_dir)
        prepare(load_spec(spec_path), ceremony_work)
        _sign_returned(ceremony_work, all_seeds)
        assemble(ceremony_work, self.run_dir)
        shutil.copy2(signed_mix_path, self.run_dir / "canon-mix-weights.cbor")

        ro_assembled = S.RUN_OBJECTS.decode(envelope.open_envelope((self.run_dir / "run-object.cbor").read_bytes())["body"])
        self.run_object = ro_assembled
        if self.scale_profile is not None:
            from mesh.control import scale_profile as _SP
            if _SP.optional(ro_assembled) != self.scale_profile:
                raise RuntimeError(
                    "the assembled run object does not carry the scale profile block the launcher derived: "
                    f"sealed={ro_assembled.get(_SP.BLOCK_KEY)!r}"
                )
            _SP.check_run_object(ro_assembled)
        seal_bytes = sign_admission_seal(
            binding=ro_assembled,
            policy_bytes=(self.run_dir / "admission-policy.cbor").read_bytes(),
            sybil_bytes=cbor.encode(ro_assembled["sybil_policy"]),
            signed_asn_snapshot=(self.run_dir / "admission-asn.cbor").read_bytes(),
            root_seed=seeds["root"],
        )
        (self.run_dir / ADMISSION_SEAL_FILE).write_bytes(seal_bytes)

        validated = validate_run_dir(self.run_dir, now_ms=now_ms, seq_len=PRODUCTION_SEQ_LEN)
        if not validated.get("ok"):
            raise RuntimeError(f"zero-learner ceremony run_dir validation failed: {validated}")

        if self.trust_dir.exists():
            shutil.rmtree(self.trust_dir)
        _install_trust(self.work_dir, self.run_dir, seeds["root"])

        # Save trunk_home_config metadata for starting T homes
        status_ports = alloc_ports(self.n_homes)
        self._home_configs = [
            {
                "home_index": i,
                "holder_id": 100 + i,
                "self_relay": self.relay_backbone_eps[self.control_relays + i],
                "dial": self.relay_backbone_eps[self.control_relays + i],
                "key_file": str(home_keys_dir / f"home-{i}.key"),
                "state_dir": str(self.work_dir / "trunk_home_state" / f"home-{i}"),
                "status_port": status_ports[i],
                "fragments": [p for p in range(self.n_fragments) if home_map_dict[p] == self.relay_backbone_eps[self.control_relays + i]],
            }
            for i in range(self.n_homes)
        ]
        self.home_status_urls = [f"http://127.0.0.1:{hc['status_port']}/status" for hc in self._home_configs]
        self._relays_env_str = relays_env_str
        self._home_map_str = home_map_str
        self._auth_path = auth_path
        self._roster_path = roster_path
        self._genesis_sha256 = genesis_sha256

    def start(self) -> None:
        """Start the complete real syncer-side cluster (with ZERO learners)."""
        try:
            import resource
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            target = min(65536, hard) if hard > 0 else 65536
            if soft < target:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except Exception:
            pass
        launch_common = str(REPO_ROOT / "ops" / "launch" / "fine3" / "launch_common.py")

        # 1. Start 3-voter real etcd
        etcd_tp = self._start_wan_control_store() if self.wan is not None else self._spawn(
            "etcd",
            "etcd",
            [
                self.python_bin, "-u", launch_common, "etcd",
                "--work-dir", str(self.work_dir),
                "--etcd", str(self.etcd_bin),
                "--duration-s", "0",
                *(["--heartbeat-interval", str(int(self.control_store_fixture["heartbeat_ms"]))]
                  if self.control_store_fixture.get("heartbeat_ms") else []),
                *(["--election-timeout", str(int(self.control_store_fixture["election_timeout_ms"]))]
                  if self.control_store_fixture.get("election_timeout_ms") else []),
                *(["--voter-hosts", ",".join(self._host("etcd", i) for i in range(3))]
                  if self.host_plan.get("etcd") else []),
            ],
            env={"GOMEMLIMIT": str(self.control_store_fixture.get("gomemlimit") or "1024MiB"), "GOGC": "50"},
        )
        etcd_info_path = self.work_dir / "etcd_info.json"
        deadline = time.monotonic() + 60.0
        while not etcd_info_path.is_file():
            if etcd_tp.proc.poll() is not None:
                raise RuntimeError(f"etcd exited early rc={etcd_tp.proc.returncode}")
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for etcd_info.json")
            time.sleep(0.2)
        etcd_info = json.loads(etcd_info_path.read_text(encoding="utf-8"))
        self.etcd_endpoints = list(etcd_info["endpoints"])
        self.etcd_cluster_id = str(etcd_info["cluster_id_hex"])

        # 2. Build corpus fixture + run zero-learner ceremony
        corpus_fx = self._build_canon_corpus_fixture()
        self._run_zero_learner_ceremony(etcd_info, corpus_fx)

        # 3. Start R real relays + pxp2p sidecars
        from ops.launch.fine3.launch_common import _child_env
        endpoints_str = ",".join(self.etcd_endpoints)
        relay_handles: list[tuple[int, TrackedProcess, int, int]] = []
        for idx in range(self.n_relays):
            bport = int(self.relay_backbone_eps[idx].rsplit(":", 1)[1])
            dport = self.relay_discovery_ports[idx]
            argv = [
                self.python_bin, "-m", "mesh.runtime.backbone.run_backbone",
                "--dyn-enable",
                "--region", f"r{idx}",
                "--port", str(bport),
                "--self", f"{self._host('relay', idx)}:{bport}",
                "--workers", str(self.relay_workers),
            ]
            for other in range(self.n_relays):
                if other != idx:
                    argv.extend(("--peer", f"{self.relay_backbone_eps[other]}=r{other}"))
            is_voter = idx < len(etcd_info["nodes"])
            ctrl_key_arg = (
                str(self.work_dir / "volumes" / f"relay-{idx}" / "control.key")
                if is_voter
                else ""
            )
            renv = _child_env(
                str(self.run_dir),
                str(self.work_dir / "volumes" / f"relay-{idx}"),
                str(self.work_dir / "volumes" / f"relay-{idx}" / "blobs"),
                endpoints_str,
                self._host("relay", idx),
                ctrl_key_arg,
                public_ip=self._host("relay", idx),
                pxp2p_port=dport,
                pxp2p_bin=str(self.pxp2p_bin),
            )
            if not is_voter:
                renv.pop("MESH_DYN_CONTROL_KEY", None)
            lth_relay = dict(self.run_object.get("legacy_trunk_home") or {})
            sealed_keep_blobs = int(lth_relay.get("keep_blobs", 8))
            sealed_ckpt_min_replicas = int(lth_relay.get("ckpt_min_replicas", 2))
            renv.update({
                "MESH_DYN_PXP2P": str(self.pxp2p_bin),
                "MESH_DYN_MAX_CONCURRENCY": str(self.dyn_max_concurrency),
                "MESH_SCALE_RELAY_SLOTS": "1",
                "MESH_DYN_JOIN_PREP_SLOTS": "24",
                "MESH_SCALE_LEAD_TOKENS": "1",
                "MESH_BACKBONE_NATIVE_THREADS": "1",
                "MESH_BACKBONE_STORE": str(self.work_dir / "volumes" / f"relay-{idx}" / "backbone.sqlite"),
                "MESH_RELAY_BLOB_GC": "1" if self.relay_blob_gc else "0",
                "MESH_BACKBONE_EVL": "1",
                "MESH_BACKBONE_WORLD_SIZE": str(self.n_owners),
                "MESH_EVL": "1",
                "MESH_TRUNK_AUTH_FILE": str(self._auth_path),
                "MESH_TRUNK_AUTH_REQUIRED": "1",
                "MESH_TRUNK_HOME_MAP": self._home_map_str,
                "MESH_TRUNK_RELAYS": self._relays_env_str,
                "MESH_TRUNK_ROUTER_FAMILY": "1" if self.router_family else "0",
                "MESH_TRUNK_CKPT_MIN_REPLICAS": str(sealed_ckpt_min_replicas),
                "MESH_TRUNK_REPLICATE_TIMEOUT_S": "15",
                "MESH_TRUNK_KEEP_CHECKPOINTS": "2",
                "MESH_TRUNK_KEEP_ABSOLUTES": "2",
                "MESH_TRUNK_KEEP_BLOBS": str(sealed_keep_blobs),
                "MESH_CANON_ROOT": str(corpus_fx["canon_root"]),
                "MESH_CANON_CIDX_DIR": str(corpus_fx["cidx_cache_dir"]),
                "MESH_OPEN_ADMISSION": "1",
                "MESH_EVL_OPEN_ADMISSION_IDENTITY_FALLBACK": "1" if self.evl_open_admission_identity_fallback else "0",
                "MESH_GRANT_PROFILE": "1" if self.grant_profile else "0",
                "PARALLAX_SCHEMA_PYTHON": self.python_bin,
                "PARALLAX_SCHEMA_PYTHONPATH": str(REPO_ROOT),
                "GOMEMLIMIT": "512MiB",
                "GOGC": "50",
                "MALLOC_ARENA_MAX": "2",
                "MESH_GRPC_TLS": "1",
                "MESH_GRPC_TLS_CA": str(self.grpc_tls_ca_path),
                "MESH_GRPC_TLS_CERT": str(self._grpc_relay_certs[idx]["cert_path"]),
                "MESH_GRPC_TLS_KEY": str(self._grpc_relay_certs[idx]["key_path"]),
                "MESH_GRPC_TLS_REQUIRE_CLIENT_AUTH": "0",
                "MESH_GRPC_TLS_RUN_GENESIS_ID": str(self.binding["run_genesis_id"]),
                "MESH_HEAD_PUBLISH_LOG_ALL": "1",
            })
            if self.relay_max_bytes is not None and self.relay_max_bytes > 0:
                renv["MESH_BACKBONE_STORE_MAX_BYTES"] = str(self.relay_max_bytes)
            if self.attestation is not None and self.attestation_release_dir:
                renv["MESH_DYN_ATTEST_RELEASE_DIR"] = str(self.attestation_release_dir)
            if self.scale_profile is not None:
                from mesh.control import scale_profile as _SP
                renv.update(_SP.role_env(self.run_object, "relay"))
            # sealed relay storage keys win over the defaults above, as in the launcher (absent: unchanged)
            from mesh.control.trunk_authority import sealed_relay_storage_env as _relay_storage_env
            renv.update(_relay_storage_env(lth_relay))
            tp = self._spawn(f"relay-{idx}", "relay", argv, env=renv)
            relay_handles.append((idx, tp, bport, dport))

        for idx, tp, bport, dport in relay_handles:
            wait_tcp(self._host("relay", idx), bport, 120.0, tp.proc, f"relay-{idx} backbone")
            wait_tcp(self._host("relay", idx), dport, 180.0, tp.proc, f"relay-{idx} pxp2p")

        # Extract bootstrap multiaddr from relay-0 pxp2p peer id
        r0_peer_file = self.work_dir / "volumes" / "relay-0" / "pxp2p.peer_id"
        if r0_peer_file.is_file():
            r0_pid = r0_peer_file.read_text(encoding="utf-8").strip()
            self.bootstrap_multiaddr = f"/ip4/{self._host('relay', 0)}/tcp/{self.relay_discovery_ports[0]}/p2p/{r0_pid}"
        else:
            # Query relay-0 pxp2p ctl port or read from relay-0 log
            self.bootstrap_multiaddr = self._discover_bootstrap_multiaddr()

        # 4. Start real Canon Origin + C Replicas (verified pinned TLS)
        self._start_canon_servers(corpus_fx)

        # 5. Start 3 separate single-key Validator OS processes + zero-validator-key TLS Admission Gateway
        self._start_validator_processes()

        # 6. Start shared pxp2p sidecar for packed learner workers & dynamic owners
        self._start_learner_sidecar()

        # 7. Start real dynamic owner OS processes (zero pre-sealed identities!):
        # they obtain validator admission over TLS, join as real control-plane members,
        # populate trunk_roster.json with their dynamically-admitted IDs (satisfying sealed
        # quorum_owners=1 and W_full > 0 for memory=candidate), and wait for homes to come up.
        roster_ready_file = self._start_dynamic_owners()

        # 8. Start T real trunk homes strictly from the sealed RunObject legacy_trunk_home profile
        # (ZERO environment overrides weakening any sealed parameter!).
        from mesh.control import trunk_authority as _TA
        from mesh.runtime.trunk_syncer import successor as _succ

        lth_sealed = dict(self.run_object.get("legacy_trunk_home") or {})
        profile_name = str(lth_sealed.get("successor_profile", "eight-bee-successor-v4"))
        home_pins = _succ.pins("home", profile=profile_name)
        sealed_scale = _TA.sealed_scale_env(self.run_object)
        env_audit_homes: list[dict[str, Any]] = []
        wave_secret_file = self.work_dir / "checkpoint_wave.secret"
        if not wave_secret_file.is_file():
            wave_secret_file.write_text(os.urandom(32).hex() + "\n", encoding="utf-8")
            os.chmod(wave_secret_file, 0o600)

        if self.trunk_signed_terms:
            self._start_term_signers()
        for hc in self._home_configs:
            idx = hc["home_index"]
            Path(hc["state_dir"]).mkdir(parents=True, exist_ok=True)
            henv: dict[str, str] = {str(k): str(v) for k, v in home_pins.items()}
            henv.update(sealed_scale)
            henv.update({
                "MESH_TRUNK_RUN_ID": self.binding["run_id"],
                "MESH_TRUNK_RUN_OBJECT": str(self.run_dir / "run-object.cbor"),
                "MESH_TRUNK_RUN_OBJECT_PATH": str(self.run_dir / "run-object.cbor"),
                "MESH_OPEN_ADMISSION_RUN_OBJECT": str(self.run_dir / "run-object.cbor"),
                "MESH_OPEN_ADMISSION_ETCD_ENDPOINTS": ",".join(self.etcd_endpoints),
                "MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID": str(self.etcd_cluster_id),
                "MESH_FLEET_GENERATION": f"gen-{self.binding['run_id'][:12]}",
                "MESH_CHECKPOINT_RELAY_ID": f"r{idx}",
                "MESH_CHECKPOINT_WAVE_SECRET_FILE": str(wave_secret_file),
                "MESH_TRUNK_RUN_EPOCH": str(self.run_epoch),
                "MESH_TRUNK_RELAYS": self._relays_env_str,
                "MESH_TRUNK_SELF_RELAY": hc["self_relay"],
                "MESH_TRUNK_DIAL": hc["dial"],
                "MESH_TRUNK_HOME_MAP": self._home_map_str,
                "MESH_TRUNK_GENESIS_DIR": str(self.genesis_dir),
                "MESH_TRUNK_GENESIS_ORIGIN": "compact_export",
                "MESH_TRUNK_GENESIS_SHA256": self._genesis_sha256,
                "MESH_TRUNK_SYNCER_ROSTER": str(self._roster_path),
                "MESH_TRUNK_SYNCER_STATE_DIR": hc["state_dir"],
                "MESH_TRUNK_SYNCER_HOLDER_ID": str(hc["holder_id"]),
                "MESH_TRUNK_HOME_KEY_FILE": hc["key_file"],
                "MESH_TRUNK_STATUS_PORT": str(hc["status_port"]),
                "MESH_TRUNK_STATUS_BIND": "127.0.0.1",
                "MESH_TRUNK_CONTROL_TOKEN": self._home_control_token,
                "MESH_TRUNK_FRAGMENTS": str(self.n_fragments),
                "MESH_TRUNK_ROUTER_FAMILY": "1" if bool(lth_sealed.get("router_family", True)) else "0",
                "MESH_TRUNK_SMALL_FLEET_COHORT": "1" if bool(lth_sealed.get("small_fleet_cohort", True)) else "0",
                "MESH_TRUNK_TICK_S": str(self.syncer_tick_s),
                "MESH_TRUNK_SYNCER_THREADS": str(self.syncer_threads),
                "OMP_NUM_THREADS": str(self.syncer_threads),
                "MALLOC_ARENA_MAX": "2",
                **self.grpc_tls_client_env(),
            })
            # Verify ZERO sealed parameters were overridden by home env
            ta_mismatches = _TA.verify_env_against_sealed_policy(self.run_object, henv)
            if ta_mismatches:
                raise RuntimeError(f"home-{idx} trunk_authority sealed-policy mismatch: {ta_mismatches}")
            sealed_checks = {
                "memory": ("MESH_TRUNK_MEMORY", str(lth_sealed.get("memory"))),
                "min_cohort": ("MESH_TRUNK_MIN_COHORT", str(lth_sealed.get("min_cohort"))),
                "close_gap_factor": ("MESH_TRUNK_CLOSE_GAP_FACTOR", str(lth_sealed.get("close_gap_factor"))),
                "close_budget": ("MESH_TRUNK_CLOSE_BUDGET", str(lth_sealed.get("close_budget"))),
                "radial_target": ("MESH_TRUNK_RADIAL_TARGET", str(lth_sealed.get("radial_target"))),
                "rda_cap_ref": ("MESH_TRUNK_RDA_CAP_REF", str(lth_sealed.get("rda_cap_ref"))),
                "rda_amp": ("MESH_TRUNK_RDA_AMP", str(lth_sealed.get("rda_amp"))),
                "outer_lr": ("MESH_TRUNK_OUTER_LR", str(lth_sealed.get("outer_lr"))),
                "r0_track_alpha": ("MESH_TRUNK_R0_TRACK_ALPHA", str(lth_sealed.get("r0_track_alpha"))),
                "weight_quality_exp": ("MESH_TRUNK_WEIGHT_QUALITY_EXP", str(lth_sealed.get("weight_quality_exp"))),
                "quorum_owners": ("MESH_TRUNK_QUORUM_OWNERS", "1"),
            }
            mismatches = {}
            for k_name, (env_k, exp_v) in sealed_checks.items():
                got_v = henv.get(env_k, "")
                if got_v != exp_v:
                    mismatches[k_name] = {"env_var": env_k, "sealed": exp_v, "actual": got_v}
            if mismatches:
                raise RuntimeError(f"home-{idx} sealed-policy env audit failed: {mismatches}")
            env_audit_homes.append({
                "home": f"home-{idx}",
                "profile": profile_name,
                "sealed_verified": {k: henv.get(ev) for k, (ev, _) in sealed_checks.items()},
                "mismatches": mismatches,
            })

            # A trunk home whose boot is refused because the control store did not answer in time
            # exits with code 3 ("boot refused: ... RETRY_UNAVAILABLE ..."). A service manager starts
            # it again; so does this launcher, at most three times, and every such restart is
            # recorded in <work_dir>/boot_restarts.json and printed. Any other exit fails the start.
            self.home_envs = {**getattr(self, "home_envs", {}), idx: dict(henv)}   # for a proof that restarts a home
            for boot_attempt in range(4):
                tp = self._spawn(
                    f"home-{idx}",
                    "trunk_home",
                    [
                        self.python_bin, "-u", str(REPO_ROOT / "ops" / "a1" / "run_syncer_home.py"),
                        "--resume", "auto",
                        *[str(a).format(home_index=idx) for a in getattr(self, "home_extra_args", ())],
                    ],
                    env=henv,
                    status_url=f"http://127.0.0.1:{hc['status_port']}/status",
                )
                try:
                    wait_http_plain_ok(f"http://127.0.0.1:{hc['status_port']}/healthz", 90.0, tp.proc, f"home-{idx}")
                    break
                except RuntimeError:
                    try:
                        last = tp.log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1][:300]
                    except (OSError, IndexError):
                        last = ""
                    retryable = tp.proc.returncode == 3 and "boot refused" in last and "RETRY_UNAVAILABLE" in last
                    if boot_attempt == 3 or not retryable:
                        raise
                    self.boot_restarts.append({"label": f"home-{idx}", "attempt": boot_attempt + 1,
                                               "exit_code": tp.proc.returncode, "last_log_line": last})
                    (self.work_dir / "boot_restarts.json").write_text(
                        json.dumps(self.boot_restarts, indent=2) + "\n", encoding="utf-8")
                    print(f"[sim] home-{idx} boot refused (retryable), starting it again ({boot_attempt + 1}/3): {last}", flush=True)
                    self.processes = [p for p in self.processes if p is not tp]
                    time.sleep(2.0)

        self.env_audit = {
            "sealed_profile": profile_name,
            "sealed_legacy_trunk_home": {
                k: v for k, v in lth_sealed.items() if k not in ("home_pubkeys", "home_map")
            },
            "homes": env_audit_homes,
            "sealed_overrides_present": False,
            "scale_profile": self.scale_profile,
            "cpu_sets": dict(self.cpu_sets),
            "process_env": dict(self.process_env_audit),
            "grpc_tls_enabled": bool(self.grpc_tls_ca_path),
            "grpc_tls_ca_sha256": self.grpc_tls_ca_sha256,
            "canon_tls_enabled": bool(self._canon_tls_sha256),
            "admission_tls_enabled": True,
        }
        (self.work_dir / "env_audit.json").write_text(json.dumps(self.env_audit, indent=2), encoding="utf-8")

        # Release dynamic owners now that all homes are healthy and loaded with their roster
        roster_ready_file.write_text("ready\n", encoding="utf-8")
        if self.wan is not None:
            self.wan.start_host_load(self)

    def _start_wan_control_store(self) -> TrackedProcess:
        """Regions fixture: the voters the plan names (3 or 5), each in the region the plan gives it."""
        n = len(self.wan.voter_sites)
        ports = alloc_ports(3 * n)
        vplan = self.wan.voter_plan(ports[:n], ports[n:2 * n], ports[2 * n:])
        for v in vplan["voters"]:
            self.wan.register(self, int(v["client"].rsplit(":", 1)[1]), v["site"], f"store-client-{v['index']}")
            self.wan.register(self, int(v["peer"].rsplit(":", 1)[1]), v["site"], f"store-peer-{v['index']}",
                              same_port=True, only_from=sorted(set(self.wan.voter_sites)))
        self.wan.commit(self)
        vplan_path = self.work_dir / "wan" / "voter_plan.json"
        vplan_path.write_text(json.dumps(vplan, indent=1), encoding="utf-8")
        return self._spawn(
            "etcd", "etcd",
            [self.python_bin, "-u", str(REPO_ROOT / "ops" / "launch" / "fine3" / "wan_shim" / "etcd_voters.py"),
             "--work-dir", str(self.work_dir), "--etcd", str(self.etcd_bin), "--voter-plan", str(vplan_path),
             "--heartbeat-interval", str(int(self.control_store_fixture.get("heartbeat_ms") or 50)),
             "--election-timeout", str(int(self.control_store_fixture.get("election_timeout_ms") or 500))],
            env={"GOMEMLIMIT": str(self.control_store_fixture.get("gomemlimit") or "1024MiB"), "GOGC": "50"},
        )

    def _wan_register(self, ports_by_name: dict[str, int], role: str) -> None:
        """Regions fixture: endpoints that are about to exist, each on the host of the process that will serve it."""
        if self.wan is None:
            return
        for name, port in ports_by_name.items():
            self.wan.register(self, int(port), self.wan.site_of(name, role), name)
        self.wan.commit(self)

    def _start_validator_processes(self) -> None:
        from mesh.data.canon_server import generate_self_signed_tls

        v_cert, v_key, v_sha = generate_self_signed_tls(
            self.work_dir / "validator_tls",
            san_ips=tuple(dict.fromkeys(("127.0.0.1", self._host("gateway", 0),
                                         *(self._host("validator", i) for i in range(len(self._validator_seeds)))))))
        self.admission_tls_sha256 = v_sha
        keys_dir = self.work_dir / "keys"
        ro_path = self.run_dir / "run-object.cbor"

        val_ids = sorted(self._validator_seeds.keys())
        ports = alloc_ports(len(val_ids) + 1)
        val_ports = ports[: len(val_ids)]
        gw_port = ports[-1]
        self._wan_register({vid: val_ports[i] for i, vid in enumerate(val_ids)}, "validator_signer")
        self._wan_register({"admission-gateway": gw_port}, "admission_gateway")

        self.validator_urls = []
        for idx, vid in enumerate(val_ids):
            vport = val_ports[idx]
            vurl = f"https://{self._host('validator', idx)}:{vport}"
            self.validator_urls.append(vurl)
            tp = self._spawn(
                vid,
                "validator_signer",
                [
                    self.python_bin, "-u", "-m", "mesh.sim.validator_node",
                    "signer",
                    "--validator-id", vid,
                    "--seed-file", str(keys_dir / f"{vid}.seed"),
                    "--run-object", str(ro_path),
                    "--host", self._host("validator", idx),
                    "--port", str(vport),
                    "--tls-cert", str(v_cert),
                    "--tls-key", str(v_key),
                    # Each validator re-issues the run's bootstrap source with its own key (only
                    # when the run sealed a relay tier policy; see mesh.discovery.source_reissue).
                    "--source-reissue-run-dir", str(self.run_dir),
                    # what this validator signed of the validator set chain (used only under sealed rotation)
                    "--link-state-file", str(keys_dir / f"{vid}.validator-set-signed.json"),
                    # store recovery variant only: the validator's own witness of the control store
                    *(["--etcd-endpoints", ",".join(self.etcd_endpoints),
                       "--witness-state-dir", str(self.work_dir / "validator_witness" / vid)]
                      if self._store_recovery_variant else []),
                    *(["--attestation-release-dir", str(self.attestation_release_dir)]
                      if self.attestation is not None and self.attestation_release_dir else []),
                ],
                status_url=f"{vurl}/healthz",
            )
            wait_https_pinned_ok(f"{vurl}/healthz", v_sha, 30.0, tp.proc, vid)

        gw_url = f"https://{self._host('gateway', 0)}:{gw_port}"
        gw_tp = self._spawn(
            "admission-gateway",
            "admission_gateway",
            [
                self.python_bin, "-u", "-m", "mesh.sim.validator_node",
                "gateway",
                "--run-object", str(ro_path),
                "--control-seed-file", str(keys_dir / "control-service.seed"),
                "--validator-urls", ",".join(self.validator_urls),
                "--validator-tls-sha256", v_sha.hex(),
                "--etcd-endpoints", ",".join(self.etcd_endpoints),
                "--etcd-cluster-id", self.etcd_cluster_id,
                "--host", self._host("gateway", 0),
                "--port", str(gw_port),
                "--tls-cert", str(v_cert),
                "--tls-key", str(v_key),
            ],
            status_url=f"{gw_url}/healthz",
        )
        wait_https_pinned_ok(f"{gw_url}/healthz", v_sha, 30.0, gw_tp.proc, "admission-gateway")
        self.admission_url = gw_url

    def query_admission_stats(self) -> dict[str, Any]:
        if not self.admission_url or not self.admission_tls_sha256:
            return {}
        try:
            code, doc = pinned_https_json(
                f"{self.admission_url.rstrip('/')}/healthz",
                None,
                tls_sha256=self.admission_tls_sha256,
                method="GET",
                timeout_s=5.0,
            )
            return doc if code == 200 else {}
        except Exception:
            return {}

    def _start_dynamic_owners(self) -> Path:
        owners_dir = self.work_dir / "owners"
        owners_dir.mkdir(parents=True, exist_ok=True)
        roster_ready_file = owners_dir / "roster_ready"
        self.owner_composers = []
        self.owner_node_ids = []
        self.owner_result_files = []
        self.owner_procs = []
        ready_files: list[Path] = []

        for oi in range(self.n_owners):
            cid = oi
            self.owner_composers.append(cid)
            r_file = owners_dir / f"owner_{oi}_ready.json"
            res_file = owners_dir / f"owner_{oi}_result.json"
            spec_file = owners_dir / f"owner_{oi}_spec.json"
            spec = {
                "owner_index": oi,
                "composer_id": cid,
                "work_dir": str(owners_dir / f"o{oi}"),
                "ready_out": str(r_file),
                "roster_ready_file": str(roster_ready_file),
                "result_out": str(res_file),
                "relay_endpoint": self.relay_backbone_eps[oi % len(self.relay_backbone_eps)],
                "trunk_relays": list(self.relay_backbone_eps),
                "trust_dir": str(self.trust_dir),
                "sidecar_ctl": self.sidecar_ctl,
                "admission_url": self.admission_url,
                "admission_tls_sha256": self.admission_tls_sha256.hex(),
                "genesis_dir": str(self.genesis_dir),
                "home_pubkeys": {str(k): v.hex() for k, v in self.home_pubkeys.items()},
                "package_digest": self.package_digest.hex(),
                "run_epoch": self.run_epoch,
                "seed": self.seed,
                "step_time_s": self.owner_step_s,
                "steps_per_round": 24,
                "tokens_per_step": 4096,
            }
            if self.attestation is not None and self.attestation_owner_config is not None:
                spec["attestation"] = {"run_object": str(self.run_dir / "run-object.cbor"),
                                       "config": dict(self.attestation_owner_config)}
            spec_file.write_text(json.dumps(spec, indent=2), encoding="utf-8")
            tp = self._spawn(
                f"owner-{oi}",
                "expert_owner",
                [self.python_bin, "-u", "-m", "mesh.sim.expert_owner", "--spec", str(spec_file)],
                env={
                    "OMP_NUM_THREADS": "1",
                    "MALLOC_ARENA_MAX": "2",
                    # Where the control store is (read by an owner only when grant-bound evidence is sealed).
                    "MESH_OPEN_ADMISSION_ETCD_ENDPOINTS": ",".join(self.etcd_endpoints),
                    "MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID": str(self.etcd_cluster_id),
                    "MESH_TRUNK_HOME_MAP": self._home_map_str,
                    "MESH_TRUNK_RELAYS": self._relays_env_str,
                    "MESH_TRUNK_ROUTER_FAMILY": "1",
                    **self.grpc_tls_client_env(),
                },
            )
            self.owner_procs.append(tp)
            self.owner_result_files.append(res_file)
            ready_files.append(r_file)

        # Wait for all dynamic owners to obtain admission and join dynamically
        # (with emulated regions a member's first heartbeats take up to minutes: a run ended at start on 90 s)
        deadline = time.monotonic() + (90.0 if self.wan is None else 420.0)
        owner_docs: list[dict[str, Any]] = []
        for oi, (tp, rf) in enumerate(zip(self.owner_procs, ready_files)):
            while not rf.is_file():
                if tp.proc.poll() is not None:
                    raise RuntimeError(f"owner-{oi} exited early with code {tp.proc.returncode}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out waiting for dynamic owner-{oi} ready.json")
                time.sleep(0.2)
            odoc = json.loads(rf.read_text(encoding="utf-8"))
            owner_docs.append(odoc)
            self.owner_node_ids.append(int(odoc["node_id"]))

        # Write dynamically admitted owners to trunk_roster.json and /reload every trunk home
        # (replaces static genesis roster; zero pre-sealed participant identities!)
        members_map: dict[str, Any] = {}
        for odoc in owner_docs:
            members_map[str(odoc["node_id"])] = {
                "incarnation": int(odoc["incarnation"]),
                "weight": 1.0,
                "owner": True,
                "max_tokens_per_step": int(odoc["max_tokens_per_step"]),
                "nominal_tokens_per_step": int(odoc["nominal_tokens_per_step"]),
                "active_for_mass": True,
            }
        roster_doc = {"roster_epoch": 1, "members": members_map}
        tmp_ros = self._roster_path.with_suffix(".tmp")
        tmp_ros.write_text(json.dumps(roster_doc, indent=2), encoding="utf-8")
        os.replace(tmp_ros, self._roster_path)
        return roster_ready_file

    def stop_owners_and_collect(self) -> list[dict[str, Any]]:
        """Gracefully stop dynamic owner processes so they flush their final results for oracle verification."""
        for tp in self.owner_procs:
            if tp.proc.poll() is None:
                try:
                    tp.proc.terminate()
                except Exception:
                    pass
        # With emulated regions an owner's offer in flight takes 6 to 20 s (its relay is far from the store): an
        # owner ended after 12 s had not written its submission log, and the independent checker then called
        # every offer of that owner "unknown" (an unpublished measurement, run n32_sr_move2: 15 divergences, one owner).
        deadline = time.monotonic() + (12.0 if self.wan is None else 120.0)
        for tp in self.owner_procs:
            if tp.proc.poll() is None:
                rem = max(0.1, deadline - time.monotonic())
                try:
                    tp.proc.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    try:
                        tp.proc.kill()
                    except Exception:
                        pass
        out: list[dict[str, Any]] = []
        for rf in self.owner_result_files:
            if rf.is_file():
                try:
                    out.append(json.loads(rf.read_text(encoding="utf-8")))
                except Exception:
                    pass
        return out

    def _discover_bootstrap_multiaddr(self) -> str:
        ready_path = self.work_dir / "volumes" / "relay-0" / "control-state" / "pxp2p" / "ready.json"
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if ready_path.is_file():
                doc = json.loads(ready_path.read_text(encoding="utf-8"))
                listen = str(doc.get("listen") or f"/ip4/{self._host('relay', 0)}/tcp/{self.relay_discovery_ports[0]}")
                peer_id = str(doc.get("peer_id") or "").strip()
                if peer_id:
                    return f"{listen}/p2p/{peer_id}"
            time.sleep(0.2)
        raise RuntimeError(f"could not discover relay-0 bootstrap multiaddr in {ready_path}")

    def _start_canon_servers(self, corpus_fx: dict[str, Any]) -> None:
        from mesh.data.canon_server import generate_self_signed_tls

        cert_path, key_path, cert_sha = self._canon_tls_cert, self._canon_tls_key, self._canon_tls_sha256
        keys_dir = self.work_dir / "keys"
        rep_sk = SigningKey.generate()
        (keys_dir / "canon-replica.seed").write_bytes(bytes(rep_sk))
        (keys_dir / "canon-replica.pub").write_bytes(bytes(rep_sk.verify_key))

        origin_url = f"https://{self._host('canon', 0)}:{self._origin_port}"
        env = {
            "MESH_CANON_ROOT": str(corpus_fx["canon_root"]),
            "MESH_CANON_CIDX_DIR": str(corpus_fx["cidx_cache_dir"]),
            "MESH_CANON_RUN_OBJECT": str(self.run_dir / "run-object.cbor"),
        }
        origin_argv = [
            self.python_bin, "-u", "-m", "mesh.data.canon_server",
            "--canon-root", str(corpus_fx["canon_root"]),
            "--manifest", str(self._canon_man_json_path),
            "--signed-manifest", str(self._canon_man_path),
            "--control-pubkey-file", str(self._control_pub_file),
            "--val-dir", str(corpus_fx["val_dir"]),
            "--cidx-cache-dir", str(corpus_fx["cidx_cache_dir"]),
            "--host", self._host("canon", 0),
            "--port", str(self._origin_port),
            "--tls-cert", str(cert_path),
            "--tls-key", str(key_path),
            "--run-dir", str(self.run_dir),
            "--etcd-endpoints", ",".join(self.etcd_endpoints),
            "--etcd-cluster-id", self.etcd_cluster_id,
            "--allow-pubkey-file", str(keys_dir / "canon-replica.pub"),
            "--io-workers", "8",
            *(["--auth-workers", str(int(self.control_store_fixture["corpus_auth_workers"]))]
              if self.control_store_fixture.get("corpus_auth_workers") else []),
        ]
        tp = self._spawn("canon-origin", "corpus", origin_argv, env=env, status_url=f"{origin_url}/healthz")
        wait_https_pinned_ok(f"{origin_url}/healthz", cert_sha, 30.0, tp.proc, "canon-origin")

        for r_idx, rport in enumerate(self._replica_ports):
            rep_url = f"https://{self._host('canon', 1 + r_idx)}:{rport}"
            cache_dir = self.work_dir / f"replica_cache_{r_idx}"
            cache_dir.mkdir(parents=True, exist_ok=True)
            rep_argv = [
                self.python_bin, "-u", "-m", "mesh.data.canon_server",
                "--upstream-url", origin_url,
                "--cache-dir", str(cache_dir),
                "--cache-max-bytes", str(512 << 20),
                "--upstream-tls-sha256", cert_sha.hex(),
                "--replica-node-seed-file", str(keys_dir / "canon-replica.seed"),
                "--host", self._host("canon", 1 + r_idx),
                "--port", str(rport),
                "--tls-cert", str(cert_path),
                "--tls-key", str(key_path),
                "--control-pubkey-file", str(self._control_pub_file),
                "--run-dir", str(self.run_dir),
                "--etcd-endpoints", ",".join(self.etcd_endpoints),
                "--etcd-cluster-id", self.etcd_cluster_id,
                "--allow-pubkey-file", str(keys_dir / "canon-replica.pub"),
                "--io-workers", "8",
                *(["--auth-workers", str(int(self.control_store_fixture["corpus_auth_workers"]))]
                  if self.control_store_fixture.get("corpus_auth_workers") else []),
            ]
            rtp = self._spawn(f"canon-replica-{r_idx}", "corpus_replica", rep_argv, env=env, status_url=f"{rep_url}/healthz")
            wait_https_pinned_ok(f"{rep_url}/healthz", cert_sha, 30.0, rtp.proc, f"canon-replica-{r_idx}")

    def _start_learner_sidecar(self) -> None:
        from mesh.identity.keys import _atomic_write as _id_write
        from mesh.node_supervisor.node_key import encode_libp2p_private as _enc_nk
        sidecar_dir = self.work_dir / "learner_sidecar"
        sidecar_dir.mkdir(parents=True, exist_ok=True)
        sc_sk = SigningKey.generate()
        sc_seed = bytes(sc_sk)
        sc_peer = ids.peer_id(bytes(sc_sk.verify_key))
        _id_write(sidecar_dir / "node.key", _enc_nk(sc_seed))
        _id_write(sidecar_dir / "node.seq", cbor.encode({"peer_id": sc_peer, "last_seq": 1}))
        _id_write(sidecar_dir / "launch_generation", b"1")
        _id_write(sidecar_dir / "join.seq", cbor.encode({"peer_id": sc_peer, "sequences": {}}))
        (sidecar_dir / "capacity-class").write_text("spark-gb10-128\n", encoding="utf-8")
        ctl_port = alloc_ports(1)[0]
        from mesh.control import production_policy as _pp_caps
        _pp_caps.refuse_pxp2p_too_old_for_run(self.pxp2p_bin, self.run_dir, where="simulator learner sidecar")
        argv = [
            str(self.pxp2p_bin),
            "--parallax-role", "participant",
            "--supervised-identity",
            "--volume", str(sidecar_dir),
            "--api", f"127.0.0.1:{ctl_port}",
            "--bootstrap", self.bootstrap_multiaddr,
            "--root-pub", self._root_pub_hex,
        ]
        senv = {
            "MESH_NODE_ROLE": "trainer",
            "MESH_PX_LISTEN": "0",
            "MESH_PX_ENABLE_QUIC": "0",
            "PX_ROOT": str(sidecar_dir),
            "PARALLAX_VOLUME": str(sidecar_dir),
            "PARALLAX_SCHEMA_PYTHON": self.python_bin,
            "PARALLAX_SCHEMA_PYTHONPATH": str(REPO_ROOT),
            "GOMEMLIMIT": "512MiB",
            "GOGC": "50",
        }
        # The learners' shared sidecar asks the relays for the signed head when it starts. While the
        # relays' own sidecars do not serve one yet it exits with RETRY_UNAVAILABLE (code 89,
        # "WITHHELD"). A node supervisor starts it again; so does this launcher, at most six times
        # ten seconds apart, recording every restart like the trunk home restarts above.
        # Regions fixture only: with delays on its links the sidecar opens its control port BEFORE its first fetch is
        # answered, and exits with the same code 89 afterwards (smoke of an unpublished measurement: `fetch_rejected closure
        # schema`, exit 89, and the owners then wait 45 s for trust anchors in vain). So there the launcher also
        # watches the sidecar for 12 s after the port opened, and allows twelve restarts. Without the fixture: as before.
        _last = 12 if self.wan is not None else 6
        for boot_attempt in range(_last + 1):
            tp = self._spawn("learner-pxp2p", "sidecar", argv, env=senv)
            try:
                wait_tcp("127.0.0.1", ctl_port, 30.0, tp.proc, "learner-pxp2p")
                if self.wan is not None:
                    _stable = time.monotonic() + 12.0
                    while time.monotonic() < _stable:
                        if tp.proc.poll() is not None:
                            raise RuntimeError(f"learner-pxp2p exited with code {tp.proc.returncode} after its port opened")
                        time.sleep(0.25)
                break
            except RuntimeError:
                if boot_attempt == _last or tp.proc.returncode != 89:
                    raise
                self.boot_restarts.append({"label": "learner-pxp2p", "attempt": boot_attempt + 1,
                                           "exit_code": tp.proc.returncode, "last_log_line": "RETRY_UNAVAILABLE (89)"})
                (self.work_dir / "boot_restarts.json").write_text(
                    json.dumps(self.boot_restarts, indent=2) + "\n", encoding="utf-8")
                print(f"[sim] learner-pxp2p boot refused (retryable), starting it again ({boot_attempt + 1}/{_last})", flush=True)
                self.processes = [p for p in self.processes if p is not tp]
                time.sleep(10.0)
        self.sidecar_ctl = f"127.0.0.1:{ctl_port}"

    def stop(self) -> None:
        """Stop all processes we started by exact PID (never pkill)."""
        # Reverse order: owners, workers, sidecars, admission/validators, corpus, trunk homes, relays, etcd
        for tp in reversed(self.processes):
            if tp.proc.poll() is None:
                try:
                    os.killpg(os.getpgid(tp.proc.pid), signal.SIGTERM)
                except Exception:
                    try:
                        tp.proc.terminate()
                    except Exception:
                        pass
        deadline = time.monotonic() + 8.0
        for tp in reversed(self.processes):
            if tp.proc.poll() is None:
                rem = max(0.1, deadline - time.monotonic())
                try:
                    tp.proc.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(tp.proc.pid), signal.SIGKILL)
                    except Exception:
                        try:
                            tp.proc.kill()
                        except Exception:
                            pass
        for fh in self._log_fhs:
            try:
                fh.close()
            except Exception:
                pass
        self._log_fhs.clear()
