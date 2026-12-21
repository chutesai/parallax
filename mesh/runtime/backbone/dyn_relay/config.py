"""R0 config. Paths/keys are never included in repr or startup log messages.

[DECISION] Launcher-owned flags remain untouched. All R0 settings are supplied
through MESH_DYN_* environment variables or this explicit configuration API.
Run directory canonical files: run-object.cbor, cluster-genesis.cbor,
control-service-cert.cbor, route-spec.cbor, root.pub, voters.cbor,
initial-relay-set.cbor (control-signed seq 1), relays.cbor (per-relay signed
peer_record, relay_cert, operator_cert plus peer_id/node_pubkey).
Voters carry etcd mappings/control-member certs; relays need not be voters.
"""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from mesh.control.genesis import verify_plan
from mesh.identity.keys import guard_fixture_key
from mesh.wire import cbor, envelope


@dataclass(frozen=True)
class RelayConfig:
    endpoints: tuple[str, ...]
    run_dir: Path = field(repr=False)
    node_volume: Path = field(repr=False)
    blob_dir: Path = field(repr=False)
    state_dir: Path = field(repr=False)
    control_key: Path | None = field(default=None, repr=False)
    backend_network_ids: tuple[str, ...] = ()
    allow_legacy_unmarked: bool = False
    # Where this relay finds signed releases (and, beside each, the release's protection-library secret)
    # for sealed attestation and learner_protection. A location only: what is done with it is selected by
    # the sealed run keys. None: releases come from the control store alone.
    attestation_release_dir: Path | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls, env=None, *, allow_legacy_unmarked: bool = False):
        env = os.environ if env is None else env
        if not env.get("MESH_DYN_RUN_DIR"):
            raise ValueError("MESH_DYN_RUN_DIR required for configured dyn relay")

        def path(name):
            if not env.get(name):
                raise ValueError(name + " required")
            return Path(env[name]).resolve()

        endpoints = tuple(
            e.strip()
            for e in env.get("MESH_DYN_ETCD_ENDPOINTS", "").split(",")
            if e.strip()
        )
        if not endpoints:
            raise ValueError("MESH_DYN_ETCD_ENDPOINTS required")
        for e in endpoints:
            parsed = urlsplit(e)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or not parsed.port
            ):
                raise ValueError("invalid etcd endpoint")
        networks = tuple(
            e.strip()
            for e in env.get("MESH_DYN_BACKEND_NETWORK_IDS", "").split(",")
            if e.strip()
        )
        if len(set(networks)) != len(networks) or any(
            len(n.encode()) > 64
            or re.fullmatch(r"admin:[a-z0-9-]{1,32}/[A-Za-z0-9._-]{1,32}", n) is None
            for n in networks
        ):
            raise ValueError("invalid configured backend network IDs")
        node = path("MESH_DYN_NODE_VOLUME")
        return cls(
            endpoints,
            path("MESH_DYN_RUN_DIR"),
            node,
            Path(env.get("MESH_DYN_BLOB_DIR", str(node / "blobs"))).resolve(),
            Path(env.get("MESH_DYN_STATE_DIR", str(node / "control-state"))).resolve(),
            Path(env["MESH_DYN_CONTROL_KEY"]).absolute()
            if env.get("MESH_DYN_CONTROL_KEY")
            else None,
            networks,
            bool(allow_legacy_unmarked),
            Path(env["MESH_DYN_ATTEST_RELEASE_DIR"]).resolve() if env.get("MESH_DYN_ATTEST_RELEASE_DIR") else None,
        )

    def plan(self, now_ms):
        return RelayConfig.read_plan(
            self.run_dir,
            now_ms,
            allow_legacy_unmarked=bool(getattr(self, "allow_legacy_unmarked", False)),
        )

    @staticmethod
    def read_plan(
        run_dir,
        now_ms,
        *,
        root_pubkey: bytes | None = None,
        require_production: bool = False,
        allow_legacy_unmarked: bool = False,
    ):
        def read(name):
            return (run_dir / name).read_bytes()

        from mesh.control import production_policy as _PP

        root = read("root.pub")
        cg_ver = _PP.peek_cluster_genesis_version(run_dir)
        pinned_root = _PP.resolve_pinned_root_pubkey(run_dir, root_pubkey=root_pubkey, env=os.environ)
        if pinned_root is not None:
            if root != pinned_root:
                raise _PP.ProductionPolicyError(
                    "REFUSED_UNTRUSTED_RUN_OBJECT",
                    "relay-read-plan: run_dir/root.pub does not match pinned root public key outside run_dir",
                )
            root = pinned_root
        elif require_production or (cg_ver is not None and (cg_ver >= 3 or cg_ver < 0)):
            raise _PP.ProductionPolicyError(
                "REFUSED_MISSING_PINNED_ROOT_KEY",
                f"relay-read-plan: run directory {run_dir} contains a version 3 (or invalid) cluster-genesis.cbor; "
                "refusing to trust run_dir/root.pub without a pinned root public key outside run_dir",
            )
        guard_fixture_key(root, "root")
        raw = read("run-object.cbor")
        # The unsigned hint selects validation only. verify_plan authenticates
        # the version, signed capability/map closure and every binding below.
        version = envelope.open_envelope(raw)["_body"].get("v")
        extra = {}
        if version == 2:
            extra = dict(capability_limits=read("capability-limits.cbor"),
                cluster_map=cbor.decode(read("cluster-map.cbor")),
                cluster_geneses=(read("cluster-geneses.cbor")
                    if (run_dir / "cluster-geneses.cbor").exists() else None))
        plan = verify_plan(
            raw,
            cbor.decode(read("route-spec.cbor")),
            root_pubkey=root,
            cluster_genesis_env=read("cluster-genesis.cbor"),
            control_service_cert_env=read("control-service-cert.cbor"),
            now_ms=now_ms,
            supported_run_versions=(1, 2),
            **extra,
        )
        from mesh.control import production_policy as _PP
        _PP.enforce_trusted_process_run_object_policy(
            plan.run_object,
            cluster_genesis=plan.cluster_genesis,
            require_production=require_production,
            allow_legacy_unmarked=allow_legacy_unmarked,
            where="relay-read-plan",
        )
        return plan

    def control_seed(self, expected_pubkey):
        if self.control_key is None:
            return None
        # Open without following a last-component symlink; errors omit key path.
        try:
            fd = os.open(self.control_key, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            raise ValueError("control-service key cannot be opened") from None
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_mode & 0o077:
                raise PermissionError(
                    "control-service key must be private regular file"
                )
            seed = f.read(33)
        if len(seed) != 32 or envelope.pubkey_of_seed(seed) != expected_pubkey:
            raise ValueError("control-service key does not match verified certificate")
        guard_fixture_key(expected_pubkey, "control-service")
        return seed


# C-RC2-28: A1 currently omits admission_slots from RUN_OBJECT. This is the
# sealed S1 default, independent of RelaySet data/grant capacity.
S1_ADMISSION_SLOTS = 16
MAX_SCALED_ADMISSION_SLOTS = 1024


def scale_relay_slots_enabled(run_object=None) -> bool:
    """Whether this relay scales its admission slots. A run that seals open admission scales: no
    environment variable turns that off (design ruling). Without it the variable decides, as before."""
    if isinstance(run_object, dict) and bool(run_object.get("open_admission")):
        return True
    raw = os.environ.get("MESH_SCALE_RELAY_SLOTS", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def admission_slots(run_object, *, env=None):
    _ = env
    slots = run_object.get("admission_slots", S1_ADMISSION_SLOTS) if isinstance(run_object, dict) else S1_ADMISSION_SLOTS
    if type(slots) is not int or slots < 1:
        raise ValueError("admission_slots must be a positive integer")
    sealed_slots = isinstance(run_object, dict) and "admission_slots" in run_object
    # a run that seals admission_slots has that many: the variable raises only the unsealed default
    if scale_relay_slots_enabled(run_object) and not sealed_slots:
        env_raw = os.environ.get("MESH_DYN_MAX_CONCURRENCY", "").strip()
        if env_raw:
            try:
                req = int(env_raw)
            except ValueError:
                req = 0
            if req > slots:
                slots = min(MAX_SCALED_ADMISSION_SLOTS, req)
    return slots


def admission_class_limits(run_object, *, base_slots: int | None = None, env=None) -> dict[str, int]:
    """Compute per-class relay admission slot limits from sealed RunObject policy (W6.1 / Item 3).

    Isolates control/heartbeat/lease traffic from join, trunk, and blob transfers.
    Sealed ``run_object["relay_tier_policy"]["class_slots"]`` takes precedence and
    is never overridden by process environment variables.
    """
    _ = env
    base = admission_slots(run_object) if base_slots is None else int(base_slots)
    if base < 1:
        raise ValueError("base_slots must be a positive integer")
    ro_classes: dict = {}
    if isinstance(run_object, dict):
        pol = run_object.get("relay_tier_policy")
        if isinstance(pol, dict) and isinstance(pol.get("class_slots"), dict):
            ro_classes.update(pol["class_slots"])
        if isinstance(run_object.get("admission_classes"), dict):
            ro_classes.update(run_object["admission_classes"])
    defaults = {
        "control": max(64, base * 4),
        "join": max(32, base * 2),
        "trunk": max(32, base * 2),
        "blob": max(32, base * 2),
    }
    out: dict[str, int] = {}
    for cls, default_val in defaults.items():
        val = ro_classes[cls] if cls in ro_classes else default_val
        if type(val) is not int or val < 1:
            raise ValueError(f"admission class {cls} slots must be a positive integer")
        out[cls] = val
    return out


def effective_join_slots(run_object, *, base_slots: int | None = None, env=None) -> int:
    """Return join pipeline concurrency: exact base 589306942 rule ``min(8, base)`` when classed admission is OFF (Item 7)."""
    from mesh.runtime.backbone.admission_control import classed_admission_enabled
    base = admission_slots(run_object, env=env) if base_slots is None else int(base_slots)
    if classed_admission_enabled(run_object, env=env):
        return admission_class_limits(run_object, base_slots=base, env=env)["join"]
    return min(8, base)


def effective_server_workers(run_object, *, base_slots: int | None = None, legacy_headroom: int = 64, env=None) -> int:
    """Return gRPC server worker target: exact base admission_slots when classed admission is OFF."""
    from mesh.runtime.backbone.admission_control import classed_admission_enabled
    source = os.environ if env is None else env
    base = admission_slots(run_object, env=source) if base_slots is None else int(base_slots)
    if classed_admission_enabled(run_object, env=source):
        limits = admission_class_limits(run_object, base_slots=base, env=source)
        return recommended_server_workers(limits, legacy_headroom=legacy_headroom, env=source)
    return base


def recommended_server_workers(class_limits: dict[str, int], *, legacy_headroom: int = 64, env=None) -> int:
    """Size the gRPC server ThreadPoolExecutor from class limits plus legacy/trunk headroom (W6.2)."""
    source = os.environ if env is None else env
    total = sum(int(v) for v in class_limits.values()) + max(0, int(legacy_headroom))
    cap_raw = source.get("MESH_BACKBONE_MAX_WORKERS")
    if cap_raw is not None and cap_raw.strip() != "":
        cap = int(cap_raw.strip())
        if cap >= 1:
            return min(total, cap)
    return total


# [DECISION] Bound GIL handoff latency for the relay's short control I/O calls.
# This is a Python scheduling quantum, independent of every sealed deadline,
# RPC/transaction bound and service-loop fairness wait. An explicit launcher
# MESH_BACKBONE_SWITCH_INTERVAL_S setting (including 0) keeps its meaning.
DYN_THREAD_SWITCH_SECONDS = 0.001


def configure_thread_scheduling():
    import sys

    if "MESH_BACKBONE_SWITCH_INTERVAL_S" not in os.environ:
        sys.setswitchinterval(min(sys.getswitchinterval(), DYN_THREAD_SWITCH_SECONDS))
