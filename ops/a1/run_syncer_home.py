#!/usr/bin/env python3
"""Syncer HOME process for one relay host (track S7; design
`ops/a0/SYNCER_ALGORITHM_20260904.md` v7 sections 2, 5, 7, 8, 11, 15.1).

One process per relay host owns the fragments `homes_of(relays)[self]`
(6 of 24 on the four production relays): it dials the relay ON ITS OWN
HOST (INV: syncer<->relay never leaves the host; relay<->relay legs are
the relay's own 10.x VPC peers), builds S3's `RelaySyncerTransport`,
constructs S1a's `TrunkSyncer` from the trainer's genesis export (or
resumes from the newest replicated checkpoint + records + retained
packets), runs the tick loop on the wall clock and serves a small JSON
status endpoint.

    run_syncer_home.py [--env-file F] [--dry-run | --ticks N | --finalize]
                       [--status-port P] [--status-bind A] [--no-status]
                       [--release-on-exit] [--resume auto|never|require]

Environment (every knob; `ops/a1/syncer_home.env.example` documents the
production values; `start_syncer_home.sh` sources the host's env file):

  MESH_TRUNK_RUN_ID            the run id every box uses (== MESH_FEDERATED_RELORA_RUN_ID)   [required]
  MESH_TRUNK_RUN_EPOCH         run epoch (fresh per launch attempt; == the boxes' MESH_TRUNK_RUN_EPOCH)  [0]
  MESH_TRUNK_RELAYS            the LOGICAL relay set, name=host:port,... -- the SAME string as the
                               relays' MESH_BACKBONE_CSRDA_RELAYS / the boxes' pin (home map input)  [required]
  MESH_TRUNK_SELF_RELAY        this host's entry in that set (host:port, the relay's --self)          [required]
  MESH_TRUNK_DIAL              where the transport dials: 127.0.0.1:<port of SELF>                    [derived]
  MESH_TRUNK_GENESIS_DIR       the trainer's genesis export (ops/a1/genesis_manifest.py)             [required]
  MESH_TRUNK_GENESIS_ORIGIN    seed (default) | compact_export: what the genesis must declare (export init)
  MESH_TRUNK_GENESIS_SHA256    sealed sha256 over the genesis digests (export init); "" = unchecked
  MESH_TRUNK_MIGRATED_STATE_DIR  migrated home checkpoints (scripts/migrate_gdn2_ownership.py --out/home):
                               fragment_XXX/{checkpoint.json,pub.bin,u.bin,controller.bin,meta.bin} at
                               version 0 under this run epoch; verified against the genesis digests. A
                               relay checkpoint (the home already ran) still wins under --resume auto. [unset]
  MESH_TRUNK_SYNCER_ROSTER     roster.json (members, owners, weights, throughput ceilings)           [required]
  MESH_TRUNK_ASSIGNMENT_POLL_S follow the relay's ACTIVE owner assignment for roster roles (0 = off)
  MESH_TRUNK_BOUNDS_FILE       bounds.json (Bounds.to_dict()); absent = unbounded under MESH_TRUNK_BOUNDS_ID
  MESH_TRUNK_SYNCER_STATE_DIR  lease.json / checkpoint_pointer.json / config.json / control.token  [~/trunk_syncer_state/<run_id>]
  MESH_TRUNK_SYNCER_HOLDER_ID  STABLE integer holder id of this home (never reuse across hosts)     [100 + home index]
  MESH_TRUNK_STATUS_PORT       status endpoint port                                                  [9610]
  MESH_TRUNK_STATUS_BIND       status endpoint bind address; POSTs are loopback-only regardless      [127.0.0.1]
  MESH_TRUNK_CONTROL_TOKEN     token for POST /reconfigure, /finalize, /reload; generated into
                               <state_dir>/control.token (mode 600) when unset
  MESH_TRUNK_TICK_S            loop cadence in seconds                                               [1.0]
  MESH_TRUNK_SYNCER_LEASE_TTL_S  lease ttl asked of the relay (0 = the relay's MESH_TRUNK_LEASE_TTL_S) [0]
  MESH_TRUNK_SYNCER_TIMEOUT_S  per-RPC timeout                                                       [120]
  MESH_TRUNK_SYNCER_THREADS    torch CPU threads (0 = torch default)                                 [0]
  MESH_TRUNK_RECONFIGURE_FILE  JSON of RECONFIGURABLE changes re-read on SIGHUP                      [<state_dir>/reconfigure.json]
  MESH_CODE_VERSION            stamped into every record (start script: the deploy stamp)
  MESH_OUTER_MOMENTUM_RULE     gated (default) or force_apply_0.9_capped (D5); pinned per version
  MESH_LAMBDA_SEAL             1 refuses live outer momentum controls, including reset
  MESH_TRUNK_*                 every section-11 knob (SyncerLoopConfig.from_env / syncer_config_from_env):
                               MESH_TRUNK_MEMORY, MESH_TRUNK_FRAGMENTS, MESH_TRUNK_H, MESH_TRUNK_MIN_COHORT, ...

Signals: SIGTERM / SIGINT finish the current tick (an in-flight commit is
retried inside it), persist the lease beside the checkpoint pointer and
exit 0 WITHOUT handing the lease back (a restart of the same holder
re-presents it: same term, no wait); `--release-on-exit` hands it back
instead (decommission). SIGHUP re-reads the reconfigure file and the
roster file.

Status endpoint (GET, any client on the bind address):
  /status   JSON: per fragment version / digest / sealed / clock / close reasons / late_fraction /
            service_s p50+p99 / config_epoch / memory_mode; lease state; alarms; metrics
  /healthz  200 "ok" while the loop runs and the lease is held, 503 otherwise
Control (POST, loopback peers only, header X-Mesh-Control-Token or JSON "token"):
  /reconfigure  body {"memory_mode": "candidate", ...} -> TrunkSyncer.reconfigure(**changes) (applied at
                each fragment's next version boundary; the record's stats carry config_epoch)
  /reload       re-read the roster file (TrunkSyncer.update_roster)
  /finalize     seal every home fragment at the next tick (FINAL records), keep serving status

`--finalize` (CLI) boots the home (re-presenting its lease; the live
process must be stopped first), seals every fragment and prints the
digest vector. `--dry-run` boots against the relay, runs ONE tick,
prints the status document and releases the lease (the test path).
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import secrets
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence

_HERE = Path(__file__).resolve()
_REPO = _HERE.parents[2]
if str(_REPO) not in sys.path:                 # the stamped tree on a relay host has no install
    sys.path.insert(0, str(_REPO))

from ops.a1 import genesis_manifest as gm  # noqa: E402

# D3' prepare acknowledgement row (publish_roster_ack; ops/fleet/start_line.RosterAckCollector)
ROSTER_ACK_SCHEMA = "joiner_roster_ack:1"
ROSTER_ACK_HEARTBEAT = "heartbeat-rhome.json"

logger = logging.getLogger("syncer_home")

DEFAULT_STATUS_PORT = 9610
CONTROL_TOKEN_FILE = "control.token"
RECONFIGURE_FILE = "reconfigure.json"
SERVICE_WINDOW = 200            # records per fragment kept for the service-time percentiles
RECENT_WINDOW = 16              # records per fragment exposed verbatim in /status (learning progress)


# How long a home at its start waits for its relay's TLS run-binding check when the relay could not be
# reached at the first probe (and never longer than the per-request limit MESH_TRUNK_SYNCER_TIMEOUT_S, which
# is what a first request on a connecting channel waited before the check existed). The launcher gives a
# home 180 s to answer on its status port (launch_common.py --status-port-timeout-s): this stays inside it.
HOME_START_RELAY_WAIT_S = 120.0


class HomeError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# env / config
# --------------------------------------------------------------------------

def load_env_file(path: str | os.PathLike, env: dict | None = None) -> dict:
    """KEY=VALUE lines (`export ` prefix, quotes and comments tolerated);
    values already in the environment WIN (the start script sources the
    file with set -a; a CLI --env-file only fills what is missing)."""
    env = os.environ if env is None else env
    added = {}
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            if "=" not in line:
                raise HomeError(f"{path}: unparsable line {line!r}")
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            if k not in env:
                env[k] = v
                added[k] = v
    return added


def parse_relays(raw: str) -> list[str]:
    """`name=host:port,host:port,...` -> endpoints (the trainer's parse:
    everything after the FIRST '=')."""
    out = []
    for chunk in str(raw).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        endpoint = chunk.split("=", 1)[1].strip() if "=" in chunk else chunk
        if ":" not in endpoint:
            raise HomeError(f"relay entry {chunk!r} is not host:port")
        out.append(endpoint)
    if not out:
        raise HomeError("MESH_TRUNK_RELAYS is empty")
    return out


def _int_env(env: Mapping[str, str], name: str, default: int) -> int:
    raw = str(env.get(name, "")).strip()
    return int(raw) if raw else int(default)


def _float_env(env: Mapping[str, str], name: str, default: float) -> float:
    raw = str(env.get(name, "")).strip()
    return float(raw) if raw else float(default)


class HomeConfig:
    """Everything the launcher reads from the environment (validated)."""

    def __init__(
        self,
        env: Mapping[str, str] | None = None,
        *,
        require_production: bool = False,
        allow_legacy_unmarked: bool = False,
    ) -> None:
        env = os.environ if env is None else env
        self.require_production = bool(require_production)
        self.allow_legacy_unmarked = bool(allow_legacy_unmarked)
        if self.require_production and self.allow_legacy_unmarked:
            raise HomeError(
                "REFUSED_CONFLICTING_FLAGS: --allow-legacy-unmarked-run-object cannot be combined with --production"
            )
        self.run_id = str(env.get("MESH_TRUNK_RUN_ID", "")).strip()
        if not self.run_id:
            raise HomeError("MESH_TRUNK_RUN_ID is required (the boxes' run id)")
        self.run_epoch = _int_env(env, "MESH_TRUNK_RUN_EPOCH", 0)
        self.relays = parse_relays(env.get("MESH_TRUNK_RELAYS", ""))
        self.self_relay = str(env.get("MESH_TRUNK_SELF_RELAY", "")).strip()
        if self.self_relay not in self.relays:
            raise HomeError(f"MESH_TRUNK_SELF_RELAY={self.self_relay!r} is not in MESH_TRUNK_RELAYS {self.relays}")
        port = self.self_relay.rsplit(":", 1)[1]
        self.dial = str(env.get("MESH_TRUNK_DIAL", "")).strip() or f"127.0.0.1:{port}"
        self.genesis_dir = str(env.get("MESH_TRUNK_GENESIS_DIR", "")).strip()
        if not self.genesis_dir:
            raise HomeError("MESH_TRUNK_GENESIS_DIR is required (ops/a1/genesis_manifest.py)")
        # Genesis origin (2026-09-12, continued pretraining from an export):
        # "" / "seed" = the trainer's own version-0 export; "compact_export"
        # = a fleet init bundle's genesis (mesh/runtime/export_init.py).
        # The release seals it with the digest identity so a home never
        # boots a from-export launch from a seed genesis or vice versa.
        self.genesis_origin = str(env.get("MESH_TRUNK_GENESIS_ORIGIN", "")).strip()
        self.genesis_sha256 = str(env.get("MESH_TRUNK_GENESIS_SHA256", "")).strip()
        # GDN2 ownership migration (scripts/migrate_gdn2_ownership.py): the
        # migrated home checkpoints (version 0 under this run epoch, carrying
        # the K velocity / controller / residual) boot the fragments instead
        # of a bare genesis. Unset (default) == the genesis/resume path.
        self.migrated_state_dir = str(env.get("MESH_TRUNK_MIGRATED_STATE_DIR", "")).strip() or None
        self.roster_file = str(env.get("MESH_TRUNK_SYNCER_ROSTER", "")).strip()
        self.dynamic_roster = str(env.get("MESH_TRUNK_DYNAMIC_ROSTER", "0")).strip().lower() in (
            "1", "true", "yes", "on",
        )
        self.admission_poll_s = _float_env(env, "MESH_TRUNK_ADMISSION_POLL_S", 2.0)
        self.admission_store_grace_s = _float_env(env, "MESH_TRUNK_ADMISSION_STORE_GRACE_S", 30.0)
        if not self.roster_file and not self.dynamic_roster:
            raise HomeError("MESH_TRUNK_SYNCER_ROSTER is required (roster.json) unless MESH_TRUNK_DYNAMIC_ROSTER=1")
        self.bounds_file = str(env.get("MESH_TRUNK_BOUNDS_FILE", "")).strip() or None
        self.bounds_id = str(env.get("MESH_TRUNK_BOUNDS_ID", "")).strip() or "unbounded"
        self.fragments = _int_env(env, "MESH_TRUNK_FRAGMENTS", 24)
        raw_nh = _int_env(env, "MESH_TRUNK_N_HOMES", 0)
        self.n_homes: int | None = raw_nh if raw_nh > 0 else None
        self.dynamic_homes = str(env.get("MESH_TRUNK_DYNAMIC_HOMES", "0")).strip().lower() in (
            "1", "true", "yes", "on",
        )
        from mesh.runtime.trunk_home_map import compute_home_map, resolve_home_map, home_map_binding
        if not str(env.get("MESH_TRUNK_HOME_MAP", "")).strip() and self.n_homes is not None:
            self.home_map = compute_home_map(self.relays, n_fragments=self.fragments, n_homes=self.n_homes)
        else:
            self.home_map = resolve_home_map(self.relays, env=env, n_fragments=self.fragments)
        self.home_map_binding = home_map_binding(self.run_epoch, env=env, relays=self.relays, n_fragments=self.fragments)
        sorted_relays = sorted(set(self.relays))
        self.home_index = sorted_relays.index(self.self_relay)
        holder_raw = str(env.get("MESH_TRUNK_SYNCER_HOLDER_ID", "")).strip()
        try:
            self.holder_id = int(holder_raw) if holder_raw else 100 + self.home_index
        except ValueError as exc:
            raise HomeError("MESH_TRUNK_SYNCER_HOLDER_ID must be an integer (the relay lease keys on it)") from exc
        default_state = os.path.join(os.path.expanduser("~"), "trunk_syncer_state", self.run_id)
        self.state_dir = str(env.get("MESH_TRUNK_SYNCER_STATE_DIR", "")).strip() or default_state
        self.status_port = _int_env(env, "MESH_TRUNK_STATUS_PORT", DEFAULT_STATUS_PORT)
        self.status_bind = str(env.get("MESH_TRUNK_STATUS_BIND", "")).strip() or "127.0.0.1"
        self.control_token = str(env.get("MESH_TRUNK_CONTROL_TOKEN", "")).strip()
        self.tick_s = _float_env(env, "MESH_TRUNK_TICK_S", 1.0)
        self.lease_ttl_s = _float_env(env, "MESH_TRUNK_SYNCER_LEASE_TTL_S", 0.0)
        self.timeout_s = _float_env(env, "MESH_TRUNK_SYNCER_TIMEOUT_S", 120.0)
        self.envelope_pull_workers = _int_env(env, "MESH_TRUNK_HOME_PULL_WORKERS", 3)
        if not 1 <= self.envelope_pull_workers <= 8:
            raise HomeError("MESH_TRUNK_HOME_PULL_WORKERS must be in [1, 8]")
        self.threads = _int_env(env, "MESH_TRUNK_SYNCER_THREADS", 0)
        self.reconfigure_file = str(env.get("MESH_TRUNK_RECONFIGURE_FILE", "")).strip() or os.path.join(
            self.state_dir, RECONFIGURE_FILE)
        self.density_file = str(env.get("MESH_TRUNK_DENSITY_FILE", "")).strip() or os.path.join(
            self.state_dir, "density_request.json")
        self.stamp = str(env.get("MESH_TRUNK_SYNCER_STAMP", "")).strip()
        # B5 live promotion: follow the relay's ACTIVE owner assignment —
        # the trunk role weight (owner / learner) of every roster member
        # flips at the next window after an adoption or handoff activates
        # (mesh/runtime/assignment_views.roster_with_assignment). 0 = off
        # (roster.json is the only source of roles, as before).
        self.assignment_poll_s = _float_env(env, "MESH_TRUNK_ASSIGNMENT_POLL_S", 0.0)
        # D3' prepare ack (joiner roster): the start-line directory whose lease this home's
        # LaunchGate validates (TrunkSyncer: MESH_START_LINE_DIR); the ack file lands there
        self.start_line_dir = str(env.get("MESH_START_LINE_DIR", "")).strip()
        # Sealed RunObject path (authoritative source of sealed scale switches and learner_tier/non-quorum mode).
        self.run_object_path = (
            str(env.get("MESH_TRUNK_RUN_OBJECT", "")).strip()
            or str(env.get("MESH_TRUNK_RUN_OBJECT_PATH", "")).strip()
            or str(env.get("MESH_OPEN_ADMISSION_RUN_OBJECT", "")).strip()
        )
        if self.run_object_path:
            self._verify_sealed_run_object(env)
        elif self.require_production:
            # A production home takes every sealed switch from the verified run object. Without one, the
            # host's environment alone would decide them (among them the arithmetic of the outer step).
            raise HomeError(
                "REFUSED_MISSING_RUN_OBJECT: --production requires the sealed RunObject "
                "(set MESH_TRUNK_RUN_OBJECT to the signed run-object.cbor)"
            )

    def _verify_sealed_run_object(self, env: Mapping[str, str]) -> None:
        """Fail closed at startup if process env disagrees with sealed RunObject scale switches."""
        p = Path(self.run_object_path)
        if not p.is_file():
            raise HomeError(f"sealed RunObject file not found: {self.run_object_path}")
        try:
            from mesh.control import production_policy as _PP, trunk_authority as TA
            from mesh.runtime.backbone.tls import set_sealed_transport_security as _set_sealed_tls
            ctrl_pub = TA._resolve_control_pubkey_for_run_object(p, env=env)
            ro = _PP.verify_and_enforce_run_object_file(
                p,
                control_pubkey=ctrl_pub,
                env=env,
                require_production=self.require_production,
                allow_legacy_unmarked=self.allow_legacy_unmarked,
                where="trunk-home",
            )
            TA.optional(ro, allow_legacy_unmarked=self.allow_legacy_unmarked)
            _set_sealed_tls(ro)
            from mesh.control import content_keys as _content_keys
            _content_keys.set_sealed_policy(ro)      # sealed content keys: this home names itself on its blob reads
        except Exception as exc:
            raise HomeError(f"failed to verify/decode sealed RunObject {self.run_object_path}: {exc}") from exc
        mismatches = TA.verify_env_against_sealed_policy(ro, env)
        if mismatches:
            raise HomeError(
                "home environment disagrees with sealed RunObject legacy_trunk_home policy: "
                + "; ".join(mismatches)
            )

    def home_fragments(self) -> list[int]:
        return sorted(p for p, relay in self.home_map.items() if relay == self.self_relay)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id, "run_epoch": self.run_epoch, "relays": sorted(set(self.relays)),
            "self_relay": self.self_relay, "dial": self.dial, "genesis_dir": self.genesis_dir,
            "genesis_origin": self.genesis_origin or "seed", "genesis_sha256": self.genesis_sha256,
            "roster_file": self.roster_file, "bounds_file": self.bounds_file, "fragments": self.fragments,
            "home_index": self.home_index, "holder_id": self.holder_id, "state_dir": self.state_dir,
            "status": f"{self.status_bind}:{self.status_port}", "tick_s": self.tick_s, "stamp": self.stamp,
            "envelope_pull_workers": self.envelope_pull_workers,
            **self.home_map_binding,
        }


# --------------------------------------------------------------------------
# state construction: genesis or resume
# --------------------------------------------------------------------------

def _resolve_control_pubkey(
    env: Mapping[str, str],
    *,
    run_object_path: str | os.PathLike | None = None,
) -> bytes | None:
    """Resolve the 32-byte Ed25519 control-service public key used to verify ``run-object.cbor``.

    Never reads a trust key from the run object's own directory so an attacker
    cannot replace both ``run-object.cbor`` and a sibling ``control-service.pub``.
    """
    for hex_var in ("MESH_CONTROL_SERVICE_PUBKEY_HEX", "MESH_TRUNK_CONTROL_PUBKEY_HEX"):
        raw_hex = str(env.get(hex_var, "")).strip()
        if raw_hex:
            try:
                pub = bytes.fromhex(raw_hex)
                if len(pub) == 32:
                    return pub
            except ValueError:
                pass
    for path_var in ("MESH_CONTROL_PUBKEY_FILE", "MESH_TRUNK_CONTROL_PUBKEY_PATH"):
        pub_path = str(env.get(path_var, "")).strip()
        if pub_path and Path(pub_path).is_file():
            data = Path(pub_path).read_bytes()
            if len(data) == 32:
                return data
            try:
                decoded = bytes.fromhex(data.decode("utf-8").strip())
                if len(decoded) == 32:
                    return decoded
            except Exception:
                pass
    ro_dir = Path(run_object_path).resolve().parent if run_object_path else None
    auth_file = str(env.get("MESH_TRUNK_AUTH_FILE", "")).strip()
    if auth_file and Path(auth_file).is_file():
        ap = Path(auth_file).resolve()
        if ro_dir is None or ap.parent != ro_dir:
            try:
                doc = json.loads(ap.read_text(encoding="utf-8"))
                c_hex = str(doc.get("control_service_pubkey_hex", "") or "").strip()
                if c_hex:
                    pub = bytes.fromhex(c_hex)
                    if len(pub) == 32:
                        return pub
            except Exception:
                pass
    if ro_dir is not None:
        for cand in (
            ro_dir.parent / "keys" / "control_service.pub",
            ro_dir.parent / "keys" / "control-service.pub",
            ro_dir.parent.parent / "keys" / "control_service.pub",
            ro_dir.parent.parent / "keys" / "control-service.pub",
        ):
            if cand.is_file() and cand.resolve().parent != ro_dir:
                data = cand.read_bytes()
                if len(data) == 32:
                    return data
    return None


def _activate_native_kernels_or_fail(ro: Mapping[str, Any]) -> None:
    """Bind process native-kernel state from a verified sealed RunObject; refuse to start on mismatch."""
    from mesh.native import NativeKernelPolicyError, activate_from_run_object

    try:
        activate_from_run_object(ro)
    except NativeKernelPolicyError as exc:
        raise HomeError(f"sealed native_kernels policy failed (refusing to start): {exc}") from exc


def apply_sealed_zstd_library(syncer, run_object) -> str:
    """Sealed ``legacy_trunk_home.publication_zstd_library``: this home publishes compressed blobs only
    with that zstd binding and library version, and does not start with any other. Absent: nothing."""
    lth = (run_object or {}).get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    sealed = str((lth or {}).get("publication_zstd_library") or "") if isinstance(lth, Mapping) else ""
    if not sealed:
        return ""
    from mesh.runtime.trunk_syncer import zblob as _zblob
    try:
        _zblob.check_library(sealed)
    except (_zblob.ZBlobLibraryError, ValueError) as exc:
        raise HomeError(str(exc)) from exc
    syncer.engine.publication_zstd_library = sealed
    return sealed


def apply_sealed_home_flags(syncer, run_object) -> dict:
    """Sealed yes-or-no keys of ``legacy_trunk_home`` this home reads from the verified run object:
    ``publication_direct_fallback`` (publish.py: the smaller of the exact delta and the standard blob,
    under publication_direct) and ``router_gate_bf16`` (router_avg.gate_bf16_publication). Absent: nothing
    changes. Returns what was set."""
    pol = (run_object or {}).get("legacy_trunk_home") if isinstance(run_object, dict) else None
    out: dict = {}
    if not isinstance(pol, dict):
        return out
    if pol.get("publication_direct_fallback") is True:
        if syncer.engine.exact_publication != "direct":
            raise HomeError("sealed publication_direct_fallback needs publication_direct on this home (refusing to start)")
        syncer.engine.exact_publication = "direct_fb"
        out["publication_direct_fallback"] = True
    if pol.get("router_gate_bf16") is True:
        syncer.engine.router_gate_bf16 = True
        out["router_gate_bf16"] = True
    if pol.get("offers_stay_compact") is True:
        # the relays hand offer frames over as they were uploaded; this home's transport expands them
        if pol.get("offer_coding") != "compact1" or not hasattr(syncer.transport, "expand_kept_offers"):
            raise HomeError("sealed offers_stay_compact needs offer_coding compact1 and a relay transport on this home (refusing to start)")
        syncer.transport.expand_kept_offers = True
        out["offers_stay_compact"] = True
    return out


def apply_sealed_router_additive(syncer, run_object) -> str:
    """Sealed ``legacy_trunk_home.router_additive`` (router_avg.additive_publication): this home publishes the
    router fragment's gate weights as sparse low-bit additive updates and keeps their remainder. Read from
    the verified run object only. Absent: nothing changes."""
    from mesh.runtime.trunk_syncer import pub_additive as _pub_additive
    pol = (run_object or {}).get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    if not isinstance(pol, Mapping) or pol.get("router_additive") is None:
        return ""
    try:
        rule = _pub_additive.validate_sealed(pol["router_additive"])
    except ValueError as exc:
        raise HomeError(f"sealed router_additive is not valid (refusing to start): {exc}") from exc
    if pol.get("router_gate_bf16") is True or rule.final_exact:
        raise HomeError("sealed router_additive is not valid (refusing to start): not with router_gate_bf16 or final_exact")
    syncer.engine.router_additive = rule.mode
    return rule.mode


def apply_sealed_publication_additive(syncer, run_object) -> str:
    """Sealed ``legacy_trunk_home.publication_additive`` (pub_additive.py): this home publishes sparse
    low-bit additive updates. Read from the verified run object only. Absent: nothing changes."""
    from mesh.runtime.trunk_syncer import pub_additive as _pub_additive
    try:
        rule = _pub_additive.from_sealed(run_object)
    except ValueError as exc:
        raise HomeError(f"sealed publication_additive is not valid (refusing to start): {exc}") from exc
    if rule is None:
        return ""
    if not bool(getattr(syncer.cfg, "publication_residual", False)):
        raise HomeError("sealed publication_additive needs the publication residual (refusing to start): "
                        "without it what is not published in a version would be dropped")
    syncer.engine.exact_publication = rule.mode
    if rule.final_exact:
        syncer.final_exact = True          # sealed final_exact: the FINAL record states the remainder (final_export.py)
    return rule.mode


def sealed_publication_mode(run_object, loop_cfg) -> str | None:
    """The publication mode the appliers below give a home's engine, from the verified run object alone,
    for the replay that runs BEFORE the home exists (build_states): "" (the standard blob), "auto",
    "direct", "direct_fb", a grid or an additive mode. None without a run object (nothing is judged). With
    the router's additive rule sealed (router_additive) the mode ends in "+ra=<rule>", as
    ``sealed_publication_of`` of the running home says it."""
    if not isinstance(run_object, dict):
        return None
    from mesh.runtime.trunk_syncer import pub_additive as _pub_additive
    from mesh.runtime.trunk_syncer import pub_grid as _pub_grid
    mode = ""
    if bool(getattr(loop_cfg, "exact_publication", False)):
        mode = "direct" if bool(getattr(loop_cfg, "publication_direct", False)) else "auto"
    try:
        grid = _pub_grid.from_sealed(run_object)
        rule = _pub_additive.from_sealed(run_object)
    except ValueError as exc:
        raise HomeError(f"a sealed publication key is not valid (refusing to start): {exc}") from exc
    if grid is not None:
        mode = grid.mode
    if rule is not None:
        mode = rule.mode
    pol = run_object.get("legacy_trunk_home")
    if isinstance(pol, dict) and pol.get("publication_direct_fallback") is True and mode == "direct":
        mode = "direct_fb"
    if isinstance(pol, dict) and pol.get("router_additive") is not None:
        try:
            mode += "+ra=" + _pub_additive.validate_sealed(pol["router_additive"]).mode
        except ValueError as exc:
            raise HomeError(f"sealed router_additive is not valid (refusing to start): {exc}") from exc
    return mode


def apply_sealed_publication_grid(syncer, run_object) -> str:
    """Sealed ``legacy_trunk_home.publication_grid`` (pub_grid.py): this home rounds what it publishes to
    the sealed grid. Read from the verified run object only. Absent: nothing changes."""
    from mesh.runtime.trunk_syncer import pub_grid as _pub_grid
    try:
        grid = _pub_grid.from_sealed(run_object)
    except ValueError as exc:
        raise HomeError(f"sealed publication_grid is not valid (refusing to start): {exc}") from exc
    if grid is None:
        return ""
    if not bool(getattr(syncer.cfg, "publication_residual", False)):
        raise HomeError("sealed publication_grid needs the publication residual (refusing to start): "
                        "without it what the grid holds back would be dropped")
    syncer.engine.exact_publication = grid.mode
    return grid.mode


def apply_sealed_aggregate_bounds(bounds, syncer_cfg, run_object):
    """Sealed ``legacy_trunk_home.max_aggregate_rms_ppb``, ``max_aggregate_abs_ppb``, ``max_cumulative_rms_ppb``
    and ``cumulative_window`` (trunk_authority.sealed_aggregate_bounds): the four aggregate bounds of this
    home are the sealed ones, whatever its bounds file says; the other fields of the bounds file stand.
    Returns (bounds, syncer_cfg, the sealed values or None). Absent: nothing changes."""
    from dataclasses import replace as _replace

    from mesh.control import trunk_authority as _TA
    try:
        sealed = _TA.sealed_aggregate_bounds(run_object) if isinstance(run_object, Mapping) else None
    except ValueError as exc:
        raise HomeError(f"sealed aggregate bounds are not valid (refusing to start): {exc}") from exc
    if sealed is None:
        return bounds, syncer_cfg, None
    logger.info("home aggregate bounds from the sealed run object: %s", sealed)
    return _replace(bounds, **sealed), _replace(syncer_cfg, **sealed), dict(sealed)


def _root_pubkey_handed_to_this_process() -> bytes | None:
    """The run's root public key when the launcher handed it to this process (operator_root_key), else None.
    Used only to refuse an operator key that equals it."""
    from mesh.control import operator_root_key as _ORK
    raw = os.environ.get(_ORK.ROOT_KEY_ENV, "").strip()
    try:
        key = bytes.fromhex(raw) if raw else b""
    except ValueError:
        return None
    return key if len(key) == 32 else None


def refuse_change_of_sealed_bounds(sealed, changes) -> None:
    """A runtime change may not alter an aggregate bound the run sealed."""
    if not sealed or not isinstance(changes, Mapping) or "bounds" not in changes:
        return
    new = changes["bounds"]
    get = (lambda k: new.get(k)) if isinstance(new, Mapping) else (lambda k: getattr(new, k, None))
    differs = sorted(k for k, v in sealed.items() if get(k) is None or float(get(k)) != float(v))
    if differs:
        raise HomeError(f"REFUSED_SEALED_BOUNDS: this run sealed its aggregate bounds; a runtime change of {differs} is refused")


def apply_sealed_halt_resume(syncer, run_object, *, run_id: str, root_pubkey: bytes | None = None):
    """Sealed ``legacy_trunk_home.halt_resume_pubkey`` (mesh/runtime/trunk_syncer/halt_resume.py): a halt
    that trips this home's circuit breaker is written into the fragment's record, every home that applies
    that record holds the fragment stopped, and only the operator's signed statement reopens it. The key
    comes from the verified run object and from nowhere else. Returns the authority, or None when the run
    does not seal the key: nothing changes then. A key that is malformed, or that is the root key or a
    home key of the run, stops the home."""
    from mesh.runtime.trunk_syncer import halt_resume as _HR
    try:
        pub = _HR.sealed_pubkey(run_object) if isinstance(run_object, Mapping) else None
        if pub is None:
            return None
        lth = run_object.get("legacy_trunk_home", run_object)
        _HR.check_distinct(pub, root_pubkey=root_pubkey, home_pubkeys=(lth.get("home_pubkeys") or {}))
    except ValueError as exc:
        raise HomeError(f"sealed operator key for resuming a halted fragment is not valid (refusing to start): {exc}") from exc
    limit = int(getattr(syncer.loop_cfg, "max_consecutive_halts", _HR.SEALED_MAX_CONSECUTIVE_HALTS))
    if limit != _HR.SEALED_MAX_CONSECUTIVE_HALTS:
        raise HomeError(
            f"this run seals the operator key that resumes a halted fragment, which fixes the circuit breaker at "
            f"{_HR.SEALED_MAX_CONSECUTIVE_HALTS} consecutive halts; this home was started with {limit} "
            "(MESH_TRUNK_MAX_HALTS). Refusing to start: the checkers judge the chain by the fixed limit")
    authority = _HR.HaltResumeAuthority(run_id=str(run_id), pubkey=pub)
    syncer.attach_halt_resume(authority)
    logger.info("home: a halted fragment stays halted until the operator key %s... signs its resume (sealed halt_resume_pubkey)",
                pub.hex()[:16])
    return authority


def apply_sealed_operator_pause(syncer, run_object, *, run_id: str):
    """Sealed ``legacy_trunk_home.operator_pause`` (mesh/runtime/trunk_syncer/operator_pause.py): the holder
    of the operator key (halt_resume_pubkey) may pause and resume the trunk of the whole run by a signed
    statement in one control-store row. From the verified run object and from nowhere else. Returns the
    authority, or None when the run does not seal the key: nothing changes then."""
    from mesh.runtime.trunk_syncer import operator_pause as _OP
    try:
        authority = _OP.authority_from_policy(run_object, run_id=str(run_id)) if isinstance(run_object, Mapping) else None
    except ValueError as exc:
        raise HomeError(f"sealed operator_pause is not usable (refusing to start): {exc}") from exc
    if authority is None:
        return None
    if getattr(syncer, "halt_resume", None) is None:
        raise HomeError("sealed operator_pause needs the sealed operator key (halt_resume_pubkey) applied first")
    syncer.attach_operator_pause(authority)
    logger.info("home: the operator key %s... may pause and resume the whole run (sealed operator_pause)",
                authority.pubkey.hex()[:16])
    return authority


def poll_operator_pause(syncer, store, run_id: str, seen: dict, *, now: float | None = None) -> list:
    """Read the run's operator-pause row (operator_pause.store_key; written by ops/launch/fine3/pause_run.py,
    also while no home is up), hand a NEW row to the syncer (a pause is armed, a resume disarms), and write
    the pause record of every fragment that is due and stands between two rounds. Returns the records
    committed. A row the syncer refuses is counted and logged there once: `seen["row"]` keeps an unchanged
    wrong row from being counted on every poll. Nothing at all on a run without the sealed key."""
    from mesh.runtime.trunk_syncer import operator_pause as _OP
    if getattr(syncer, "operator_pause", None) is None:
        return []
    if store is not None:
        try:
            row, _rev = store.get(_OP.store_key(run_id))
        except Exception as exc:  # noqa: BLE001 - the store is tried again on the next poll; an armed pause stays armed
            logger.debug("operator pause row not read: %s", exc)
            row = None
        raw = None if row is None else bytes(row.value)
        if raw is not None and seen.get("row") != raw:
            seen["row"] = raw
            try:
                statement = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                statement = None                   # refused by the syncer as malformed, counted there
            try:
                syncer.arm_operator_pause(statement)
            except _OP.OperatorPauseError:
                pass
    out = []
    for p in list(syncer.fragments):
        if not syncer.operator_pause_due(p):
            continue
        try:
            rec = syncer.commit_operator_pause(p, now=now)
        except Exception as exc:  # noqa: BLE001 - a commit fault: the pause stays armed and is tried again
            logger.warning("fragment %d: operator pause record not committed yet: %s", p, exc)
            continue
        if rec is not None:
            out.append(rec)
    return out


def poll_halt_resume(syncer, store, run_id: str, seen: dict, *, now: float | None = None) -> list:
    """For every fragment this home holds stopped by a recorded halt: read the operator's statement from
    its control-store row (halt_resume.store_key; written by ops/launch/fine3/resume_halted_fragment.py,
    also while no home is up) and hand it to the syncer. Returns the resume records committed. A statement
    the syncer refuses is counted and logged there once: `seen` (fragment -> the refused row's bytes)
    keeps one unchanged wrong row from being counted on every tick. Nothing is read for a fragment that is
    not halted, and nothing at all on a run without the sealed key."""
    from mesh.runtime.trunk_syncer import halt_resume as _HR
    if getattr(syncer, "halt_resume", None) is None or store is None:
        return []
    out = []
    for p in list(syncer.fragments):
        info = syncer.halted_info(p)
        if info is None:
            continue
        try:
            row, _rev = store.get(_HR.store_key(run_id, p))
        except Exception as exc:  # noqa: BLE001 - the store is tried again on the next tick
            logger.debug("fragment %d: resume statement row not read: %s", p, exc)
            continue
        if row is None:
            continue
        raw = bytes(row.value)
        if seen.get(p) == (info["halt_version"], raw):
            continue
        try:
            statement = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            statement = None                       # refused by the syncer as malformed, counted there
        try:
            rec = syncer.resume_halted(p, statement, now=now)
        except _HR.HaltResumeError:
            seen[p] = (info["halt_version"], raw)
            continue
        except Exception as exc:  # noqa: BLE001 - no live lease yet, a commit fault: the statement is tried again
            logger.warning("fragment %d: resume statement accepted but not committed yet: %s", p, exc)
            continue
        seen.pop(p, None)
        if rec is not None:
            out.append(rec)
    return out


OUTER_ARITHMETIC_ENV = "MESH_TRUNK_OUTER_ARITHMETIC"


def apply_sealed_outer_arithmetic(syncer_cfg, run_object, env: Mapping[str, str] | None = None):
    """Sealed ``legacy_trunk_home.outer_arithmetic`` (merge.SyncerConfig): the arithmetic of the trunk outer
    step is DERIVED from the verified run object, never from the host's environment alone.

    The value is 1 when the run object seals it and 0 when the key is absent or the home has no run object
    (the arithmetic of every run made before the key). ``MESH_TRUNK_OUTER_ARITHMETIC`` selects nothing: a
    value that disagrees with the sealed one refuses the start, an unset one changes nothing. Two homes of
    one run, and a home restarted on another host, therefore cannot differ. Returns the configuration to
    run with (the same object when it already holds the sealed value)."""
    env = os.environ if env is None else env
    lth = run_object.get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    sealed = 0
    if isinstance(lth, Mapping) and "outer_arithmetic" in lth:
        raw_sealed = lth["outer_arithmetic"]
        if type(raw_sealed) is not int or raw_sealed != 1:
            raise HomeError(
                f"sealed legacy_trunk_home.outer_arithmetic must be 1 when present, got {raw_sealed!r} (refusing to start)")
        sealed = 1
    raw_env = str(env.get(OUTER_ARITHMETIC_ENV, "") or "").strip()
    if raw_env and raw_env != str(sealed):
        where = ("the sealed RunObject says legacy_trunk_home.outer_arithmetic=1" if sealed
                 else ("the sealed RunObject does not have legacy_trunk_home.outer_arithmetic (value 0)"
                       if isinstance(run_object, Mapping) else "this home has no sealed RunObject (value 0)"))
        raise HomeError(
            f"{OUTER_ARITHMETIC_ENV}={raw_env!r} disagrees with the sealed run: {where}; the arithmetic of the "
            "trunk outer step is selected by the sealed run object only (refusing to start)")
    try:
        current = int(getattr(syncer_cfg, "outer_arithmetic", 0) or 0)
    except (TypeError, ValueError):
        current = -1
    if current == sealed:
        return syncer_cfg
    import dataclasses as _dc
    if _dc.is_dataclass(syncer_cfg) and not isinstance(syncer_cfg, type):
        return _dc.replace(syncer_cfg, outer_arithmetic=sealed)
    setattr(syncer_cfg, "outer_arithmetic", sealed)
    return syncer_cfg


def _load_verified_run_object(
    run_object_path: str | os.PathLike,
    *,
    expected_run_id: str | None = None,
    control_pubkey: bytes | None,
    root_pubkey: bytes | None = None,
    env: Mapping[str, str] | None = None,
    require_production: bool = False,
    allow_legacy_unmarked: bool = False,
) -> dict[str, Any]:
    """Verify Ed25519 signature and run_id binding of a sealed ``run-object.cbor`` (Item 5)."""
    p = Path(run_object_path)
    if not p.is_file():
        raise HomeError(f"sealed RunObject file not found: {p}")
    if not isinstance(control_pubkey, (bytes, bytearray)) or len(control_pubkey) != 32:
        raise HomeError(
            "trunk home requires control_service_pubkey to verify sealed RunObject signature "
            "(set MESH_TRUNK_AUTH_FILE, MESH_TRUNK_CONTROL_PUBKEY_PATH, or MESH_TRUNK_CONTROL_PUBKEY_HEX)"
        )
    from mesh.control import production_policy as _PP
    try:
        ro = _PP.verify_and_enforce_run_object_file(
            p,
            control_pubkey=bytes(control_pubkey),
            root_pubkey=(bytes(root_pubkey) if root_pubkey is not None else None),
            env=env,
            require_production=require_production,
            allow_legacy_unmarked=allow_legacy_unmarked,
            where="trunk-home",
        )
    except _PP.ProductionPolicyError as exc:
        raise HomeError(str(exc)) from exc
    except Exception as exc:
        raise HomeError(f"sealed RunObject signature/schema verification failed ({p}): {exc}") from exc
    if expected_run_id is not None and str(ro.get("run_id", "")) != str(expected_run_id):
        raise HomeError(
            f"sealed RunObject run_id {ro.get('run_id')!r} != home run_id {expected_run_id!r}"
        )
    _activate_native_kernels_or_fail(ro)
    from mesh.runtime.backbone.tls import set_sealed_transport_security as _set_sealed_tls
    _set_sealed_tls(ro)
    from mesh.control import content_keys as _content_keys
    _content_keys.set_sealed_policy(ro)      # sealed content keys: this home names itself on its blob reads
    return ro


def _resolve_sealed_non_quorum(ro: Mapping[str, Any], *, env: Mapping[str, str] | None = None) -> bool:
    """Derive ``learners_non_quorum`` from a verified RunObject and refuse conflicting env overrides (Item 5)."""
    from mesh.control import learner_tier as _LT

    sealed = bool(_LT.is_enabled(ro))
    env_map = os.environ if env is None else env
    raw_override = str(env_map.get("MESH_TRUNK_LEARNERS_NON_QUORUM", "")).strip()
    if raw_override:
        want = raw_override.lower() in ("1", "true", "yes", "on")
        if want != sealed:
            raise HomeError(
                f"MESH_TRUNK_LEARNERS_NON_QUORUM={raw_override!r} disagrees with sealed RunObject "
                f"learner_tier.enabled={sealed}; refusing to start in the wrong mode"
            )
    return sealed


def _learners_non_quorum_from_run_object(
    run_object_path: str | os.PathLike | None,
    *,
    expected_run_id: str | None = None,
    control_pubkey: bytes | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Derive syncer non-quorum learner mode strictly from a signature-verified sealed RunObject (Item 5)."""
    env_map = os.environ if env is None else env
    if not run_object_path:
        if (
            str(env_map.get("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", "")).strip()
            or str(env_map.get("MESH_TRUNK_LEARNERS_NON_QUORUM", "")).strip()
            or str(env_map.get("MESH_TRUNK_REQUIRE_RUN_OBJECT", "")).strip() == "1"
        ):
            raise HomeError(
                "sealed RunObject path (MESH_TRUNK_RUN_OBJECT_PATH / MESH_OPEN_ADMISSION_RUN_OBJECT) "
                "is required; refusing to fall back silently"
            )
        return False
    pub = control_pubkey if control_pubkey is not None else _resolve_control_pubkey(env_map, run_object_path=run_object_path)
    ro = _load_verified_run_object(run_object_path, expected_run_id=expected_run_id, control_pubkey=pub)
    return _resolve_sealed_non_quorum(ro, env=env_map)


def verify_offer_author_signature(
    env: Any,
    packets: Mapping[tuple[str, str], bytes],
    learner_auth: Any,
    *,
    run_id: str,
    now_ms: int,
    max_skew_s: float,
    require_bound_scalars: bool,
) -> tuple[str | None, dict | None]:
    """The author's Ed25519 statement over one pulled offer, checked by the trunk home itself.

    Trust model: relays are trusted for availability, NOT for authorship. Whatever a relay hands the
    home (an envelope, its packets, the stored ``x-mesh-trunk-node-auth`` statement) is checked here
    against the author's key; the caller then compares that key with the control store's record of the
    member. Returns ``(refusal_reason, None)`` or ``(None, {pub, pid, node_id, incarnation, ts_ms,
    vouch_b64})``. There is no path without a signature, for a founding owner or anyone else."""
    from mesh.runtime.backbone.trunk_auth import (
        LEARNER_VOUCH_HEADER,
        NODE_AUTH_HEADER,
        _packet_cids_digest,
        _submit_preimage,
        _verify,
        node_id_for_pubkey,
    )
    from mesh.wire import ids as _ids

    if not isinstance(learner_auth, Mapping):
        return "missing_learner_proof", None
    node_auth_raw = learner_auth.get(NODE_AUTH_HEADER) or ""
    vouch_b64 = learner_auth.get(LEARNER_VOUCH_HEADER) or ""
    if not node_auth_raw:
        return "missing_learner_proof", None
    try:
        payload = json.loads(str(node_auth_raw))
    except Exception:
        return "malformed_node_auth", None
    if not isinstance(payload, dict) or payload.get("v") != 1:
        return "invalid_node_auth_version", None
    try:
        ts_ms = int(payload.get("ts_ms", 0))
    except (TypeError, ValueError):
        return "malformed_node_auth", None
    if abs(int(now_ms) - ts_ms) > int(float(max_skew_s) * 1000):
        return "learner_auth_timestamp_skew", None
    try:
        pub = bytes.fromhex(str(payload.get("pubkey_hex", "")))
    except ValueError:
        return "invalid_learner_pubkey", None
    if len(pub) != 32:
        return "invalid_learner_pubkey", None
    claimed_nid = int(env.node_id)
    try:
        payload_nid = int(payload.get("node_id", -1))
    except (TypeError, ValueError):
        return "malformed_node_auth", None
    if node_id_for_pubkey(pub) != claimed_nid or payload_nid != claimed_nid:
        return "spoofed_node_id", None
    pid = _ids.participant_id(pub)
    if str(payload.get("participant_id", "")) != pid:
        return "participant_id_mismatch", None
    part_inc_raw = payload.get("participant_incarnation")
    part_inc: int | None = None
    if part_inc_raw is not None:
        if type(part_inc_raw) is not int or part_inc_raw < 1:
            return "invalid_participant_incarnation", None
        part_inc = int(part_inc_raw)
    auth_incarnation = part_inc if part_inc is not None else int(env.incarnation)
    pkt_seq = sorted(((str(cls), str(kind), bytes(data)) for (cls, kind), data in packets.items()))
    pkt_sha = _packet_cids_digest(pkt_seq)
    from mesh.runtime.backbone.trunk_auth import SCALARS_BINDING_VERSION, scalars_binding_version
    binding = scalars_binding_version(payload)
    if require_bound_scalars and binding < SCALARS_BINDING_VERSION:
        return "submit_scalars_not_bound", None
    scalars_sha = None
    if binding:  # the signature also covers c_tokens, c_steps, the lane norms, the grant ids and
        # (binding 2) the envelope's control fields: fragment_generation, term, run_epoch and the rest
        from mesh.runtime.backbone.trunk_auth import _submit_scalars_digest
        try:
            env_dict = env.to_dict() if callable(getattr(env, "to_dict", None)) else dict(vars(env))
            scalars_sha = _submit_scalars_digest(env_dict, version=binding)
        except Exception:
            return "malformed_submit_scalars", None
    msg = _submit_preimage(
        run_id=str(run_id),
        fragment_id=int(env.fragment_id),
        version=int(env.version),
        node_id=claimed_nid,
        incarnation=int(env.incarnation),
        offer_id=str(env.offer_id),
        packets_sha256=pkt_sha,
        ts_ms=ts_ms,
        participant_incarnation=part_inc,
        scalars_sha256=scalars_sha,
    )
    try:
        _verify(pub, msg, str(payload.get("sig_hex", "")))
    except Exception:
        return "learner_auth_sig_invalid", None
    return None, {
        "pub": pub, "pid": pid, "node_id": claimed_nid, "incarnation": auth_incarnation, "ts_ms": ts_ms,
        "vouch_b64": str(vouch_b64),
    }


class HomeLearnerOfferVerifier:
    """Independent home-side verification of two-tier learner trunk offers (Item 5).

    Defeats a compromised/dishonest relay by verifying BOTH:
      1. Learner Ed25519 signature (``x-mesh-trunk-node-auth``) over the envelope and packet CIDs, AND
      2. ``LearnerAuthVerifier.verify(proof)`` against the control store (admission quorum, committed
         relay vouch Merkle inclusion, revocation, fencing, and live single-session pointer).
    """

    def __init__(
        self,
        *,
        run_id: str,
        run_object: Mapping[str, Any],
        learner_verifier: Any,
        clock_ms: Any = None,
        max_skew_s: float = 300.0,
        tier1_member_check: Any = None,
    ) -> None:
        self.run_id = str(run_id)
        self.ro = dict(run_object)
        self.learner_verifier = learner_verifier
        self._clock_ms = clock_ms or (lambda: int(time.time_ns() // 1_000_000))
        self.max_skew_s = float(max_skew_s)
        self._tier1_member_check = tier1_member_check
        # update_guards hooks (sealed; absent = as before): whether offers must sign their scalars
        # and grant ids, and who is told which participant an authenticated offer came from.
        from mesh.guards.grant_citation import scalars_bound as _scalars_bound
        self.require_bound_scalars = bool(_scalars_bound(run_object))
        self.on_verified_identity = None

    def verify_offer(self, env: Any, packets: Mapping[tuple[str, str], bytes]) -> str | None:
        """Return None if the offer is cryptographically authentic and admitted, else a refusal reason.

        Every offer needs the author's signature (``verify_offer_author_signature``). What differs by
        tier is only how the signing key is tied to an admitted member: a learner of the learner tier
        by its relay-vouched session proof, a member of the first tier (a founding owner: no vouch) by
        its live participant row in the control store, whose recorded key must BE the signing key."""
        import base64 as _b64

        now_ms = int(self._clock_ms())
        reason, who = verify_offer_author_signature(
            env, packets, getattr(env, "_learner_auth", None),
            run_id=self.run_id, now_ms=now_ms, max_skew_s=self.max_skew_s,
            require_bound_scalars=self.require_bound_scalars,
        )
        if reason is not None:
            return reason
        pub, pid, claimed_nid = who["pub"], who["pid"], who["node_id"]
        auth_incarnation, ts_ms, vouch_b64 = who["incarnation"], who["ts_ms"], who["vouch_b64"]
        if not vouch_b64:
            if not callable(self._tier1_member_check):
                return "missing_learner_proof"
            t1_res = self._tier1_member_check(claimed_nid, auth_incarnation, pubkey=pub)
            if t1_res is None:
                return None
            return t1_res if t1_res == "author_key_mismatch" else "missing_learner_proof"
        try:
            proof_bytes = _b64.b64decode(str(vouch_b64), validate=True)
        except Exception:
            return "malformed_learner_proof"
        try:
            verified = self.learner_verifier.verify(
                proof_bytes,
                participant_id=pid,
                incarnation=auth_incarnation,
                now_ms=now_ms,
            )
            verified_pub = bytes(verified.node_pubkey)
        except Exception as exc:
            verified_pub = self._verify_queued_expired_proof(
                exc=exc,
                proof_bytes=proof_bytes,
                pid=pid,
                incarnation=auth_incarnation,
                ts_ms=ts_ms,
                now_ms=now_ms,
            )
            if isinstance(verified_pub, str):
                return verified_pub
        if verified_pub != pub:
            return "learner_proof_pubkey_mismatch"
        if callable(self.on_verified_identity):
            self.on_verified_identity(pid, claimed_nid)
        return None

    def _verify_queued_expired_proof(
        self,
        *,
        exc: Exception,
        proof_bytes: bytes,
        pid: str,
        incarnation: int,
        ts_ms: int,
        now_ms: int,
    ) -> bytes | str:
        """Allow an offer that was cryptographically valid and unexpired at its
        signed submission time ``ts_ms`` to survive a home failover / launch-shape
        close queue delay (> session_lease_ms), while STILL enforcing live
        revocation, live fencing, live admission, live session pointer, and a
        live committed relay vouch anchor at ``now_ms``."""
        def _tag(err: Exception) -> str:
            status = getattr(err, "status", None)
            t = getattr(status, "name", None) or type(err).__name__
            t = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(t)).strip("_") or "error"
            return f"learner_proof_refused_{t.lower()}"

        status = getattr(exc, "status", None)
        if not (
            getattr(status, "name", "") == "REFUSED_AUTH"
            and "expired" in str(exc).lower()
            and 0 <= (now_ms - ts_ms) <= int(self.max_skew_s * 1000)
        ):
            return _tag(exc)
        try:
            import hashlib as _hashlib
            from mesh.control import learner_tier as _LT

            lv = self.learner_verifier
            relays = lv.active_relays() if callable(getattr(lv, "active_relays", None)) else None
            # 1. Decode proof, check subject & leaf expiry at ts_ms, verify vouch signature
            #    at ts_ms, relay binding, and Merkle inclusion proof.
            decoded = _LT.decode_session_proof(proof_bytes)
            leaf = decoded["leaf"]
            if str(leaf["participant_id"]) != pid or int(leaf["incarnation"]) != incarnation:
                return "learner_proof_refused_refused_binding"
            if ts_ms >= int(leaf["session_expires_ms"]):
                return "learner_proof_refused_refused_auth"
            vouch = _LT.verify_relay_vouch(
                decoded["vouch_bytes"],
                run_object=self.ro,
                active_relays=relays,
                now_ms=ts_ms,
                check_expiry=True,
            )
            if bytes(leaf["relay_peer_id"]) != bytes(vouch["relay_peer_id"]):
                return "learner_proof_refused_refused_binding"
            if not _LT.verify_merkle_proof(leaf, decoded["merkle_path"], vouch["session_set_root"]):
                return "learner_proof_refused_refused_auth"
            if getattr(lv, "_cache_started", False):
                lv._cache.ensure_fresh()
            # 2. Live admission check at now_ms + digest & key binding
            if "admission_record_bytes" in decoded:
                admit_raw = decoded["admission_record_bytes"]
                if getattr(lv, "_cache_started", False):
                    admit = lv._cache.verify_admission_cached(
                        admit_raw, participant_id=pid, incarnation=incarnation, now_ms=now_ms
                    )
                else:
                    admit = _LT._verify_admit(
                        admit_raw,
                        run_object=self.ro,
                        participant_id=pid,
                        incarnation=incarnation,
                        now_ms=now_ms,
                    )
            elif getattr(lv, "_cache_started", False):
                admit_raw, admit = lv._cache.read_admission_cached(pid, incarnation=incarnation, now_ms=now_ms)
            else:
                admit_raw, admit = lv.admission_store.read_admission_record(pid, incarnation=incarnation, now_ms=now_ms)
            if _hashlib.sha256(admit_raw).digest() != leaf["admission_record_digest"] or bytes(admit["node_pubkey"]) != bytes(leaf["node_pubkey"]):
                return "learner_proof_refused_refused_binding"
            # 3. Live committed relay vouch anchor at now_ms (defeats dead/partitioned relays)
            vouch_raw, vouch_lease = lv._get_committed_vouch_raw(
                vouch["relay_peer_id"], expected_min_seq=int(vouch["vouch_seq"])
            )
            committed = _LT.verify_relay_vouch(
                vouch_raw, run_object=self.ro, active_relays=relays, now_ms=now_ms, check_expiry=True,
            )
            if str(vouch_lease) != str(committed["relay_lease_id"]):
                return "learner_proof_refused_refused_auth"
            if str(vouch["relay_lease_id"]) != str(committed["relay_lease_id"]) or int(vouch["vouch_seq"]) > int(committed["vouch_seq"]):
                return "learner_proof_refused_refused_auth"
            # 4. Live revocation, fencing, and session pointer checks at now_ms!
            if getattr(lv, "_cache_started", False):
                if lv._cache.is_revoked(pid, incarnation):
                    return "learner_proof_refused_revoked"
                if lv._cache.is_fenced(pid, incarnation):
                    return "learner_proof_refused_refused_auth"
                ptr = lv._cache.get_session_pointer(pid)
            else:
                lv.admission_store.check_not_revoked_or_fenced(pid, incarnation)
                ptr = lv.admission_store.read_session_pointer(pid)
            if ptr is None or int(ptr["incarnation"]) != incarnation:
                return "learner_proof_refused_refused_auth"
            return bytes(leaf["node_pubkey"])
        except Exception as exc2:
            return _tag(exc2)


def _pull_all_packets(transport: Any, fragment_id: int) -> dict[tuple[str, str], tuple[bytes, bytes]]:
    """Every retained packet of the fragment keyed (offer_id, cls) ->
    (fresh, debt): the replay input (the soak's restart recipe)."""
    packets: dict[tuple[str, str], tuple[bytes, bytes]] = {}
    cursor = 0
    while True:
        items = transport.pull_envelopes([fragment_id], cursor)
        if not items:
            return packets
        for seq, env, pk in items:
            cursor = max(cursor, int(seq))
            for lane in env.lanes:
                packets[(env.offer_id, lane.cls)] = (pk[(lane.cls, "fresh")], pk.get((lane.cls, "debt"), b""))


def registered_home_pubkeys(
    run_object: Mapping[str, Any] | None, env: Mapping[str, str] | None = None,
) -> dict[int, bytes] | None:
    """The run's registered trunk home keys (holder id -> Ed25519 public key):
    the sealed ``legacy_trunk_home.home_pubkeys`` of the verified run object,
    else the ``home_pubkeys`` of the operator's trunk auth file
    (MESH_TRUNK_AUTH_FILE, the file the relays read the same keys from).
    None when the run registers none. The home's transport verifies every
    checkpoint it reads from a relay against these keys; a registered set
    that cannot be read stops the home (never a silent fall back to no check)."""
    env = os.environ if env is None else env
    raw: Any = None
    source = ""
    lth = run_object.get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    if isinstance(lth, Mapping) and lth.get("home_pubkeys"):
        raw, source = lth.get("home_pubkeys"), "sealed run object legacy_trunk_home.home_pubkeys"
    else:
        auth_file = str(env.get("MESH_TRUNK_AUTH_FILE", "") or "").strip()
        if auth_file:
            try:
                raw = json.loads(Path(auth_file).read_text(encoding="utf-8")).get("home_pubkeys")
            except Exception as exc:  # noqa: BLE001
                raise HomeError(f"trunk auth file {auth_file} cannot be read for the registered home keys: {exc}") from exc
            source = f"trunk auth file {auth_file}"
    if not raw:
        return None
    try:
        keys = {int(holder): bytes.fromhex(str(key)) for holder, key in dict(raw).items()}
        if any(len(key) != 32 for key in keys.values()):
            raise ValueError("a home key is not 32 bytes")
    except Exception as exc:  # noqa: BLE001
        raise HomeError(f"registered home keys in {source} are malformed: {exc}") from exc
    return keys


def build_states(cfg: HomeConfig, transport: Any, manifest: Mapping[str, Any], fragments: Sequence[int], *,
                 syncer_cfg: Any, bounds: Any, views: Mapping[int, Mapping[str, Any]], resume: str,
                 sealed_publication: str | None = None) -> tuple[dict, dict, dict]:
    """(states, since_seq, origin) for the home fragments: the newest
    replicated checkpoint + records + retained packets replayed (S1a's
    `replay`), else genesis from the manifest. A fragment whose relay head
    moved past version 0 without a checkpoint is refused (a genesis start
    there would fork the chain).

    A checkpoint the transport refuses as NOT AUTHENTIC (no registered home
    signed it: see ``RelaySyncerTransport.get_checkpoint``) is never loaded.
    The home then does what it does without a checkpoint, and says why: it
    replays every committed record from the genesis state when the relay
    still has them all and the replay reaches the relay head; otherwise it
    refuses to start with an error naming the refused checkpoint."""
    from mesh.runtime.backbone.trunk_transport import CheckpointNotAuthentic
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, replay_streaming, replay_streaming_from_state

    digests = gm.manifest_digests(manifest)
    states: dict[int, Any] = {}
    since_seq: dict[int, int] = {}
    origin: dict[int, str] = {}
    for p in fragments:
        inspector = getattr(transport, "bootstrap_head_info", transport.head_info)
        head = inspector(p)
        if head.get("stale"):
            raise HomeError(f"fragment {p}: stale relay head cannot authorize home bootstrap")
        found = None
        refused = ""
        if resume != "never":
            try:
                found = transport.get_checkpoint(p)
            except CheckpointNotAuthentic as exc:
                refused = f"; the relay's checkpoint was REFUSED as not authentic ({exc.reason})"
                logger.error(
                    "fragment %d: CHECKPOINT REFUSED, not loaded: %s. The home will replay the committed records "
                    "from genesis if the relay still has all of them, and otherwise will not start", p, exc,
                )
                found = None
            except Exception as exc:  # noqa: BLE001 - a relay without the RPC / transient
                logger.warning("fragment %d: get_checkpoint failed (%s); treating as no checkpoint", p, exc)
                found = None
        if found is not None:
            ckpt, payloads = found
            records = [rec for rec, _blob in transport.poll_records(p, int(ckpt.version))]
            st = replay_streaming(
                ckpt, payloads, records, transport,
                fragment_id=p, cfg=syncer_cfg, bounds=bounds, views=views.get(p),
                sealed_publication=sealed_publication,
            )
            states[p] = st
            since_seq[p] = int(getattr(ckpt, "ingest_seq", 0))
            origin[p] = f"resume:ckpt@v{int(ckpt.version)}+{len(records)}rec"
            if head.get("known") and int(head.get("version", 0)) != int(st.version):
                raise HomeError(
                    f"fragment {p}: relay head v{head.get('version')} != replayed v{st.version}; "
                    "records or blobs are missing on this relay -- do not start (fork risk)")
            continue
        if resume == "require":
            raise HomeError(f"fragment {p}: --resume require but no checkpoint on the relay{refused}")
        if head.get("known") and int(head.get("version", 0)) > 0:
            replay_failed = ""
            if resume != "never" and not getattr(cfg, "migrated_state_dir", None):
                try:
                    records = [rec for rec, _blob in transport.poll_records(p, 0)]
                    if records:
                        pub = gm.load_pub(manifest, p, verify=True)
                        layout = gm.layout_of(manifest, p)
                        gen_st = FragmentSyncState.genesis(
                            p, pub, classes=layout.classes, digest=digests[p], views=views.get(p),
                        )
                        st = replay_streaming_from_state(
                            gen_st,
                            records,
                            transport,
                            fragment_id=p,
                            run_epoch=cfg.run_epoch,
                            start_cursor=0,
                            cfg=syncer_cfg,
                            bounds=bounds,
                            views=views.get(p),
                            sealed_publication=sealed_publication,
                        )
                        if int(st.version) == int(head.get("version", 0)):
                            states[p] = st
                            since_seq[p] = 0
                            origin[p] = f"resume:genesis+{len(records)}rec" + (
                                ":checkpoint_refused_not_authentic" if refused else "")
                            continue
                except Exception as exc:  # noqa: BLE001
                    # includes a record the relay could not show a registered home's signature for
                    # (auth_rejected from the transport): never replayed, and named in the refusal
                    replay_failed = f"; the replay of the committed records from genesis failed: {exc}"
                    logger.warning(
                        "fragment %d: genesis+records streaming replay failed at head v%s: %s",
                        p, head.get("version"), exc,
                    )
            raise HomeError(
                f"fragment {p}: relay head is v{head.get('version')} but no checkpoint exists; a genesis start "
                f"would fork the chain (run_epoch change or a purge is the operator's call){refused}{replay_failed}")
        if head.get("digest") and head.get("digest") != digests[p]:
            raise HomeError(
                f"fragment {p}: relay already registered genesis digest {head.get('digest')} != manifest {digests[p]} "
                "(another launch attempt under this run id? preflight_relay_clean.py must print CLEAN)")
        migrated = getattr(cfg, "migrated_state_dir", None)
        if migrated:
            # Migrated home state (version 0, this run epoch): the genesis Pub
            # bytes PLUS the K velocity / controller / residual / meta the
            # migration kept. Digest-checked against the manifest so the boxes'
            # version-0 verification and the home master agree bit for bit.
            from mesh.runtime.migrated_home_state import MigrationError, load_migrated_home_states

            try:
                st = load_migrated_home_states(migrated, [p], manifest_digests=digests, run_epoch=cfg.run_epoch,
                                               views=views)[p]
            except MigrationError as exc:
                raise HomeError(f"fragment {p}: migrated state refused: {exc}") from exc
            states[p] = st
            since_seq[p] = 0
            origin[p] = "migrated"
            continue
        pub = gm.load_pub(manifest, p, verify=True)
        layout = gm.layout_of(manifest, p)
        states[p] = FragmentSyncState.genesis(p, pub, classes=layout.classes, digest=digests[p], views=views.get(p))
        since_seq[p] = 0
        origin[p] = "genesis" + (":checkpoint_refused_not_authentic" if refused else "")
    return states, since_seq, origin


# --------------------------------------------------------------------------
# the home
# --------------------------------------------------------------------------

class Home:
    @staticmethod
    def check_genesis_origin(manifest: Mapping[str, Any], cfg: HomeConfig) -> dict:
        """The genesis must declare the origin the release sealed (seed vs
        compact export) and hash to the sealed digest identity."""
        from mesh.runtime.export_init import check_genesis_origin

        try:
            return check_genesis_origin(manifest, expected_origin=cfg.genesis_origin, expected_sha256=cfg.genesis_sha256)
        except ValueError as exc:
            raise HomeError(f"genesis refused: {exc}") from exc

    def __init__(self, cfg: HomeConfig, *, resume: str = "auto") -> None:
        import torch

        from mesh.runtime.backbone.trunk_transport import RelaySyncerTransport
        from mesh.runtime.trunk_syncer.syncer import SyncerLoopConfig, TrunkSyncer, syncer_config_from_env

        self.cfg = cfg
        if cfg.threads > 0:
            torch.set_num_threads(cfg.threads)
        os.makedirs(cfg.state_dir, exist_ok=True)
        self.control_token = cfg.control_token or self._ensure_token()
        self.manifest = gm.load_manifest(cfg.genesis_dir, home_map_binding=cfg.home_map_binding)
        self.genesis_identity = self.check_genesis_origin(self.manifest, cfg)
        if str(self.manifest["run_id"]) != cfg.run_id:
            raise HomeError(f"genesis manifest run_id {self.manifest['run_id']!r} != MESH_TRUNK_RUN_ID {cfg.run_id!r}")
        if int(self.manifest["run_epoch"]) != cfg.run_epoch:
            raise HomeError(f"genesis manifest run_epoch {self.manifest['run_epoch']} != MESH_TRUNK_RUN_EPOCH {cfg.run_epoch}")
        if int(self.manifest["fragments"]) != cfg.fragments:
            raise HomeError(f"genesis manifest has {self.manifest['fragments']} fragments, MESH_TRUNK_FRAGMENTS={cfg.fragments}")
        self.fragments = cfg.home_fragments()
        if not self.fragments and not cfg.dynamic_homes:
            raise HomeError(f"{cfg.self_relay} homes no fragment of {cfg.fragments} over {sorted(set(cfg.relays))}")
        self.loop_cfg = SyncerLoopConfig.from_env()
        self._verified_run_object: dict[str, Any] | None = None
        if cfg.run_object_path:
            from dataclasses import replace as _dc_replace
            ctrl_pub = _resolve_control_pubkey(os.environ, run_object_path=cfg.run_object_path)
            self._verified_run_object = _load_verified_run_object(
                cfg.run_object_path,
                expected_run_id=cfg.run_id,
                control_pubkey=ctrl_pub,
                require_production=cfg.require_production,
                allow_legacy_unmarked=cfg.allow_legacy_unmarked,
            )
            from mesh.control import open_admission as _OA_home, trunk_authority as _TA_home
            _ownerless_oa = bool(
                _OA_home.is_enabled(self._verified_run_object)
                and not (self._verified_run_object.get("owners") or [])
            )
            _sealed_mtps = _TA_home.sealed_max_tokens_per_step(self._verified_run_object)
            _loop_updates: dict[str, Any] = {
                "learners_non_quorum": _resolve_sealed_non_quorum(self._verified_run_object, env=os.environ),
                "ownerless_open_admission": _ownerless_oa,
            }
            if _sealed_mtps is not None:
                _loop_updates["auto_learner_max_tokens"] = int(_sealed_mtps)
            self.loop_cfg = _dc_replace(self.loop_cfg, **_loop_updates)
        else:
            # Fail closed if control-store / non-quorum settings are active without a verified RunObject.
            _learners_non_quorum_from_run_object(None, expected_run_id=cfg.run_id, env=os.environ)
        self.syncer_cfg = syncer_config_from_env()
        if self.syncer_cfg is None:
            raise HomeError("S1b SyncerConfig is not importable (mesh.runtime.trunk_syncer.outer)")
        self.bounds = gm.load_bounds(cfg.bounds_file, default_id=cfg.bounds_id)
        if cfg.roster_file and os.path.isfile(cfg.roster_file):
            roster_doc = gm.load_roster_doc(cfg.roster_file)
            self.roster, self.throughput, self.roster_epoch = gm.roster_from_doc(roster_doc)
            self.spares = gm.spare_ids_from_doc(roster_doc)
        elif cfg.dynamic_roster:
            self.roster, self.throughput, self.roster_epoch = {}, {}, 0
            self.spares = set()
        else:
            raise HomeError(f"roster file not found: {cfg.roster_file!r}")
        self.roster_tracker = None
        self._oa_store = None
        self._oa_reader = None
        self._oa_part = None
        self._oa_run_object = None
        self._oa_evicted_nodes: set[int] = set()
        self._oa_nid_to_pid: dict[int, str] = {}
        self._oa_init_failed: str | None = None
        self._oa_fail_closed: bool = False
        self._oa_fail_closed_reason: str = ""
        self._oa_last_healthy_at: float = time.monotonic()
        self._last_oa_poll = 0.0
        self._home_map_epoch: int = 0
        self._init_open_admission_etcd(pre_syncer=True)
        if self._oa_run_object is not None and not self.loop_cfg.ownerless_open_admission:
            from dataclasses import replace as _dc_replace2
            from mesh.control import open_admission as _OA_home2
            if _OA_home2.is_enabled(self._oa_run_object) and not (self._oa_run_object.get("owners") or []):
                self.loop_cfg = _dc_replace2(self.loop_cfg, ownerless_open_admission=True)
        # Sealed legacy_trunk_home.outer_arithmetic: from the verified run object only (the file named in this
        # home's configuration, or the one the open-admission start read), before any state is built with it.
        _arith_ro = self._verified_run_object or self._oa_run_object
        if cfg.require_production and _arith_ro is None:
            raise HomeError("REFUSED_MISSING_RUN_OBJECT: --production requires a verified sealed RunObject")
        if _arith_ro is None:
            _named = str(cfg.run_object_path or "").strip() or next(
                (os.environ.get(_n, "").strip() for _n in
                 ("MESH_OPEN_ADMISSION_RUN_OBJECT", "MESH_TRUNK_RUN_OBJECT", "MESH_TRUNK_RUN_OBJECT_PATH")
                 if os.environ.get(_n, "").strip()), "")
            if _named:
                # A run object is named but was not verified (missing file, no trusted key, bad signature):
                # its sealed value is unknown, and "absent" must not be assumed for a run that may seal 1.
                raise HomeError(
                    f"sealed RunObject {_named!r} is named but could not be verified"
                    + (f" ({self._oa_init_failed})" if self._oa_init_failed else "")
                    + "; the arithmetic of the trunk outer step is selected by the sealed run object only "
                    "(refusing to start)")
        self.syncer_cfg = apply_sealed_outer_arithmetic(self.syncer_cfg, _arith_ro, os.environ)
        # Sealed aggregate bounds (legacy_trunk_home.max_aggregate_rms_ppb and its three companions): from the
        # same verified run object, before any state is built or replayed with the bounds.
        self.bounds, self.syncer_cfg, self._sealed_aggregate_bounds = apply_sealed_aggregate_bounds(
            self.bounds, self.syncer_cfg, _arith_ro)
        # When dynamic_homes is active (e.g. a replacement home booting while a
        # failover map is live in etcd), adopt the latest signed dynamic home map
        # BEFORE computing self.fragments and claiming a relay lease.
        if cfg.dynamic_homes and self._oa_store is not None and self._oa_run_object is not None:
            try:
                from mesh.runtime.trunk_home_map import verify_signed_home_map
                _hm_row, _ = self._oa_store.get(f"/{cfg.run_id}/trunk/home_map")
                if _hm_row is not None:
                    _ver = verify_signed_home_map(
                        bytes(_hm_row.value),
                        run_object=self._oa_run_object,
                        min_epoch=1,
                        n_fragments=int(cfg.fragments),
                    )
                    cfg.home_map = dict(_ver["home_map"])
                    self.fragments = cfg.home_fragments()
                    self._home_map_epoch = int(_ver["epoch"])
                    logger.info(
                        "home %s booted with live signed dynamic home_map epoch=%d fragments=%s",
                        cfg.self_relay, self._home_map_epoch, self.fragments,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("home %s startup dynamic home_map read failed: %s", cfg.self_relay, exc)
        lc = self.loop_cfg
        if bool(getattr(lc, "anchored_due", False)) and lc.close_budget == "period" and float(getattr(lc, "close_margin_s", 0.0)) <= 0.0:
            # install-anchored boxes arrive ~H*step + install/encode/upload latency after publish:
            # a zero margin makes every p50-speed offer late by construction.
            raise HomeError("MESH_TRUNK_CLOSE_BUDGET=period+<seconds> (or MESH_TRUNK_CLOSE_MARGIN_S>0) is required with MESH_TRUNK_ANCHORED_DUE=1")
        block = int(getattr(self.syncer_cfg, "block_size", self.manifest.get("block_size", 4096)))
        bits = int(getattr(self.syncer_cfg, "value_bits", self.manifest.get("value_bits", 4)))
        self.views = {p: gm.class_views_of(self.manifest, p, block_size=block, value_bits=bits) for p in self.fragments}
        self.transport = RelaySyncerTransport(
            [cfg.dial], run_id=cfg.run_id, holder_id=cfg.holder_id, timeout_s=cfg.timeout_s,
            checkpoint_timeout_s=max(600.0, cfg.timeout_s), lease_ttl_s=cfg.lease_ttl_s, auto_renew=True,
            envelope_pull_workers=cfg.envelope_pull_workers,
            # Whose checkpoints this home loads from a relay (verified on every read; no switch).
            home_pubkeys=registered_home_pubkeys(self._verified_run_object, os.environ),
        )
        # A run with open admission (or a signing mode named in the sealed trunk home parameters)
        # does not start a home that could verify nothing it reads from a relay. Before anything is read.
        from mesh.runtime.backbone.trunk_auth import run_requires_home_signatures as _needs_home_keys
        if _needs_home_keys(self._verified_run_object) and not self.transport.verifies_checkpoints:
            self.transport.close()
            raise HomeError(
                "this run's sealed run object turns open admission on (or names the fleet_ed25519 signing mode) "
                "and this home has no home key (MESH_TRUNK_HOME_KEY_FILE) and no registered home keys "
                "(legacy_trunk_home.home_pubkeys): checkpoints and records read from a relay could not be "
                "verified. Refusing to start")
        # Sealed legacy_trunk_home.relay_ids: this home serves a SEAT; the address it dials is the
        # current holder key's address in the committed relay set, looked up again on every call.
        from mesh.runtime import trunk_seats as _trunk_seats
        self._seat_directory = (_trunk_seats.directory_from_env(self._verified_run_object, os.environ)
                                if _trunk_seats.enabled(self._verified_run_object) else None)
        # Sealed legacy_trunk_home.signed_terms: the term this home leads at is a validator-signed grant
        # to its own key, not its relay's answer (nothing happens when the key is not sealed).
        from mesh.runtime import trunk_term_grant as _term_grant
        _term_grant.attach_to_home_transport(
            self.transport, self._verified_run_object,
            store=(self._seat_directory._store if self._seat_directory is not None else self._oa_store),
            home_auth=getattr(self.transport, "_home_auth", None))
        if self._seat_directory is not None:
            def _seat_moved(_t=self.transport, _seat=cfg.self_relay) -> None:
                # the seat is held by another relay now: its lease table does not know our token
                try:
                    grant = _t.lease(_t._lease_fragments, token="")
                    # the mailbox cursors were sequence numbers of the LOST relay's store
                    core = getattr(self, "syncer", None)
                    if core is not None:
                        for _p in list(core._frag_seq):
                            core._frag_seq[_p] = 0
                    logger.warning("home %s: seat moved to another relay; lease taken there at term %d, mailbox cursors reset",
                                   _seat, int(grant))
                except Exception as exc:  # noqa: BLE001 - the renewal loop tries again
                    logger.warning("home %s: seat moved to another relay; lease not taken yet: %s", _seat, exc)

            self.transport.use_seats(
                resolve=lambda _ep, _d=self._seat_directory, _seat=cfg.self_relay: _d.resolve(_seat),
                on_move=_seat_moved)
        # A relay that could not be reached when this home opened its channel (not listening yet, or a
        # handshake that failed or timed out) has not passed the TLS run-binding check, and every request on
        # that channel is refused until it has: the three quick attempts of the first read then ended the
        # home ~2 s after its start. The check is made again here with a back-off, BEFORE the first request,
        # for at most HOME_START_RELAY_WAIT_S (inside the launcher's 180 s wait for this home's status
        # port). A relay that answers with a certificate of another run is refused at once.
        _wait_relay = getattr(self.transport, "wait_run_binding", None)
        if _wait_relay is not None:
            from mesh.runtime.backbone.trunk_transport import TrunkTransportError as _TrunkTransportError
            _t_wait = time.monotonic()
            try:
                _probes = _wait_relay(min(float(cfg.timeout_s), HOME_START_RELAY_WAIT_S))
            except _TrunkTransportError as exc:
                self.transport.close()
                raise HomeError(f"{exc} (home {cfg.self_relay}, dial {cfg.dial}): refusing to start") from None
            if _probes:
                logger.info("home %s: relay %s passed the TLS run binding check %.1f s after this home opened its "
                            "channel (%d probes); no request was sent before", cfg.self_relay, cfg.dial,
                            time.monotonic() - _t_wait, _probes)
        try:
            states, since_seq, self.origin = build_states(
                cfg, self.transport, self.manifest, self.fragments, syncer_cfg=self.syncer_cfg, bounds=self.bounds,
                views=self.views, resume=resume,
                sealed_publication=sealed_publication_mode(self._verified_run_object or self._oa_run_object, self.loop_cfg),
            )
            if self._seat_directory is not None and since_seq:
                # resumed cursors are sequence numbers of the relay that granted the last lease; when that
                # is not the seat's holder now, they mean nothing in the holder's store: start from 0
                _last = _trunk_seats.granted_through(self._seat_directory._store, cfg.run_id, self.fragments)
                _holder = self._seat_directory.holder(cfg.self_relay)
                if _last and _last != {_holder}:
                    logger.warning("home %s: the last lease was granted through another relay; mailbox cursors start at 0",
                                   cfg.self_relay)
                    since_seq = {p: 0 for p in since_seq}
        except BaseException:
            self.transport.close()
            raise
        from mesh.control import update_guards as _UG
        from mesh.guards.engine import TrunkUpdateGuard
        _ug_ro = self._verified_run_object or self._oa_run_object
        self.update_guards = TrunkUpdateGuard.from_run_object(_ug_ro, state_dir=cfg.state_dir)
        if _UG.is_enabled(_ug_ro) and self.update_guards is None:
            raise HomeError("sealed update_guards is enabled in RunObject but TrunkUpdateGuard failed to construct")
        if self.update_guards is not None:
            if getattr(self, "_oa_store", None) is not None and isinstance(_ug_ro, dict) and "run_id" in _ug_ro:
                self.update_guards.attach_grant_store(
                    self._oa_store, _ug_ro, fragment_ids=self.fragments,
                )
            _ha = getattr(self.transport, "_home_auth", None) or getattr(self.transport, "home_auth", None)
            if _ha is not None and isinstance(_ug_ro, dict) and all(k in _ug_ro for k in ("run_genesis_id", "run_id", "lineage_id")):
                self.update_guards.configure_reporter(
                    binding={
                        "run_genesis_id": str(_ug_ro["run_genesis_id"]),
                        "run_id": str(_ug_ro["run_id"]),
                        "lineage_id": str(_ug_ro["lineage_id"]),
                    },
                    signer_id=f"home-{cfg.holder_id}",
                    signer_seed=bytes(_ha.seed),
                )
            logger.info(
                "home %s update_guards=ENABLED aggregation_mode=%s state_dir=%s signed_reputation=%s",
                cfg.self_relay, self.update_guards.policy.aggregation_mode, cfg.state_dir,
                bool(_ha is not None),
            )
        else:
            logger.info("home %s update_guards=DISABLED (absent in sealed RunObject)", cfg.self_relay)
        self.syncer = TrunkSyncer(
            transport=self.transport, states=states, roster=self.roster, throughput=self.throughput, bounds=self.bounds,
            run_epoch=cfg.run_epoch, loop_cfg=self.loop_cfg, cfg=self.syncer_cfg, views=self.views,
            clock=time.monotonic, roster_epoch=self.roster_epoch, since_seq=since_seq,
            holder=str(cfg.holder_id), state_dir=cfg.state_dir, live_seed_exclude=self.spares,
            roster_tracker=self.roster_tracker, allow_empty_fragments=bool(cfg.dynamic_homes),
            update_guards=self.update_guards,
            ledger_run_fragments=range(int(cfg.fragments)),   # the genesis manifest's count, checked above
        )
        # The verified run object, however this home came by it (the file it was started with, or the one it
        # read and verified for open admission): the sealed publication keys must never be skipped because
        # one of the two attributes is empty.
        _pub_ro = self._verified_run_object or self._oa_run_object
        apply_sealed_zstd_library(self.syncer, _pub_ro)   # sealed publication_zstd_library (zblob.py)
        apply_sealed_publication_grid(self.syncer, _pub_ro)   # sealed publication_grid (pub_grid.py)
        apply_sealed_publication_additive(self.syncer, _pub_ro)   # sealed publication_additive (pub_additive.py)
        apply_sealed_home_flags(self.syncer, _pub_ro)   # sealed publication_direct_fallback, router_gate_bf16
        apply_sealed_router_additive(self.syncer, _pub_ro)   # sealed router_additive (router_avg.py)
        # sealed halt_resume_pubkey (halt_resume.py): a halted fragment stays halted until the operator resumes it
        self._halt_resume_seen: dict = {}
        self._halt_resume_store = None
        self._last_halt_resume_poll = 0.0
        self._halt_resume = apply_sealed_halt_resume(self.syncer, _pub_ro, run_id=cfg.run_id,
                                                     root_pubkey=_root_pubkey_handed_to_this_process())
        # sealed operator_pause (operator_pause.py): the same operator key pauses and resumes the whole run
        self._operator_pause_seen: dict = {}
        self._last_operator_pause_poll = 0.0
        self._operator_pause = apply_sealed_operator_pause(self.syncer, _pub_ro, run_id=cfg.run_id)
        # sealed aggregate bounds: the engine judges every version by them, whatever bounds a call carries
        self.syncer.engine.sealed_aggregate_bounds = getattr(self, "_sealed_aggregate_bounds", None)
        # Sealed legacy_trunk_home.dist_mirrors (mesh/runtime/trunk_syncer/dist.py): push every published blob
        # to the mirrors before its record is built. Selected by the sealed key only; the two variables carry
        # this home's key file and the addresses to read the mirror list from, and mean nothing without it.
        _dist_ro = self._verified_run_object or self._oa_run_object or {}
        _dist_sealed = (_dist_ro.get("legacy_trunk_home") or {}).get("dist_mirrors") if isinstance(_dist_ro, dict) else None
        if isinstance(_dist_sealed, dict):
            from mesh.runtime.trunk_syncer import dist as _dist
            self.syncer.dist_pusher = _dist.home_pusher(
                _dist_sealed, run_id=str(cfg.run_id), key_file=os.environ.get("MESH_TRUNK_DIST_KEY_FILE", "").strip() or None,
                bootstrap=[u for u in os.environ.get("MESH_TRUNK_DIST_BOOTSTRAP", "").split(",") if u.strip()])
            logger.info("home %s dist_mirrors=%s", cfg.self_relay, "PUSHING" if self.syncer.dist_pusher is not None else "SEALED_BUT_NO_KEY_OR_ADDRESS")
        self.started_at = time.time()
        self.ticks = 0
        self.records_seen = 0
        self.tick_s_window: collections.deque = collections.deque(maxlen=SERVICE_WINDOW)
        self.service: dict[int, collections.deque] = {p: collections.deque(maxlen=SERVICE_WINDOW) for p in self.fragments}
        self.close_reasons: dict[int, collections.Counter] = {p: collections.Counter() for p in self.fragments}
        self.last_record: dict[int, dict] = {}
        # the last RECENT_WINDOW records per fragment (kind, norms, applied rms): the
        # watcher's learning-progress evidence (a synchronized fleet that only
        # publishes NOOPs or zero updates is NOT learning)
        self.recent: dict[int, collections.deque] = {p: collections.deque(maxlen=RECENT_WINDOW) for p in self.fragments}
        for p in self.fragments:
            for rec in self.syncer.records(p):
                self._note_record(rec)
        self._lock = threading.RLock()
        self._status_snap_lock = threading.Lock()
        self._status_snapshot: dict[str, Any] | None = None
        from mesh.runtime.checkpoint_authority import make_home_worker
        self._checkpoint_wave_worker = make_home_worker(self)
        self._stop = threading.Event()
        self._reload = threading.Event()
        self._finalize = threading.Event()
        self.finalized: dict[int, str] = {}
        self.last_error = ""
        self.server: ThreadingHTTPServer | None = None
        self.term: int | None = None
        self._assignment_active = None          # last ACTIVE OwnerAssignment applied to the roster
        self._assignment_revision = -1
        self._assignment_next_poll = 0.0
        self._ever_held: set[int] = set()       # every node that held a live block under an applied assignment
        self._mass_admitted: frozenset = frozenset()
        self._ack_next = 0.0
        self._ack_plan_sha256 = None
        self.roster_ack: dict = {}
        self._active_ownership_epoch = None
        self._epoch_owner_node_ids: frozenset[int] = frozenset()
        self._last_home_map_poll: float = 0.0
        self._pending_home_removals: set[int] = set()
        self._adopt_failures: dict[tuple[int, int], int] = {}
        self._attach_open_admission_guard()

    def _init_open_admission_etcd(self, *, pre_syncer: bool = False) -> None:
        from mesh.control import learner_tier as _LT, open_admission as OA, schema as S
        from mesh.control.client import EtcdControlStore
        from mesh.wire import ids as _ids

        self._learner_verifier = None
        self._home_offer_verifier = None
        eps_raw = os.environ.get("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", "").strip()
        dyn_roster = bool(getattr(getattr(self, "cfg", None), "dynamic_roster", False))
        ro = getattr(self, "_verified_run_object", None)
        ro_path = (
            os.environ.get("MESH_OPEN_ADMISSION_RUN_OBJECT", "").strip()
            or os.environ.get("MESH_TRUNK_RUN_OBJECT", "").strip()
            or os.environ.get("MESH_TRUNK_RUN_OBJECT_PATH", "").strip()
            or str(getattr(getattr(self, "cfg", None), "run_object_path", "") or "").strip()
        )
        if ro is None and ro_path and Path(ro_path).is_file():
            try:
                from mesh.control import trunk_authority as _TA
                ctrl_pub = _resolve_control_pubkey(os.environ, run_object_path=ro_path)
                if ctrl_pub is not None:
                    ro = _load_verified_run_object(
                        ro_path,
                        expected_run_id=self.cfg.run_id,
                        control_pubkey=ctrl_pub,
                        require_production=bool(getattr(self.cfg, "require_production", False)),
                        allow_legacy_unmarked=bool(getattr(self.cfg, "allow_legacy_unmarked", False)),
                    )
                else:
                    ro = _TA.verify_run_object_file(ro_path, env=os.environ)
                    if str(ro.get("run_id") or "") != str(getattr(self.cfg, "run_id", "") or ""):
                        raise HomeError(
                            f"run-object run_id mismatch: got {ro.get('run_id')!r}, expected {getattr(self.cfg, 'run_id', None)!r}"
                        )
                    from mesh.runtime.backbone.tls import set_sealed_transport_security as _set_sealed_tls
                    _set_sealed_tls(ro)
                self._verified_run_object = ro
            except HomeError:
                raise
            except Exception as exc:  # noqa: BLE001
                if dyn_roster:
                    raise HomeError(f"dynamic_roster failed to decode RunObject {ro_path!r}: {exc}") from exc
                logger.warning("trunk home failed decoding RunObject %s (fail-closed): %s", ro_path, exc)
                self._oa_init_failed = str(exc)
                if not pre_syncer and getattr(self, "syncer", None) is not None:
                    self.syncer.auto_admit_guard = lambda _nid, _inc: "open_admission_unavailable"
                return
        lt_on = bool(ro is not None and _LT.is_enabled(ro))
        if lt_on and not eps_raw:
            raise HomeError(
                "learner_tier is enabled in sealed RunObject but MESH_OPEN_ADMISSION_ETCD_ENDPOINTS is unset; "
                "refusing to start trunk home without independent learner proof verification"
            )
        if not eps_raw or ro is None:
            if dyn_roster:
                raise HomeError(
                    "dynamic_roster is enabled but required control-store settings are missing "
                    f"(MESH_OPEN_ADMISSION_ETCD_ENDPOINTS={eps_raw!r}, run_object={ro_path!r}); refusing to start"
                )
            if ro is not None and OA.is_enabled(ro) and not eps_raw:
                logger.warning(
                    "trunk home open-admission sealed in RunObject but MESH_OPEN_ADMISSION_ETCD_ENDPOINTS missing (fail-closed)"
                )
                self._oa_init_failed = "missing_etcd_endpoints"
                if not pre_syncer and getattr(self, "syncer", None) is not None:
                    self.syncer.auto_admit_guard = lambda _nid, _inc: "open_admission_unavailable"
                return
            if os.environ.get("MESH_TRUNK_AUTO_LEARNERS", "").strip() in {"1", "true", "yes"} and eps_raw:
                logger.warning("trunk home auto-learners set without RunObject file; failing closed")
                self._oa_init_failed = "missing_run_object"
                if not pre_syncer and getattr(self, "syncer", None) is not None:
                    self.syncer.auto_admit_guard = lambda _nid, _inc: "open_admission_unavailable"
            return
        own_on = False
        if ro is not None:
            try:
                from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled
                own_on = bool(dynamic_ownership_epochs_enabled(ro))
            except Exception:
                own_on = False
        if not OA.is_enabled(ro) and not lt_on and not own_on:
            if dyn_roster:
                raise HomeError("dynamic_roster is enabled but open_admission is not enabled in sealed RunObject")
            return
        try:
            cid_hex = os.environ.get("MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID", "").strip()
            cid_int = int(cid_hex, 16) if cid_hex else None
            eps = [
                (e if "://" in e else f"http://{e}")
                for e in (x.strip() for x in eps_raw.split(","))
                if e
            ]
            store = EtcdControlStore(eps, timeout=2.0, expected_cluster_id=cid_int)
            part = S.Partition(str(ro["run_id"]), "members")
            hwm_path = Path(self.cfg.state_dir) / "open-admit-hwm.json" if getattr(getattr(self, "cfg", None), "state_dir", None) else None
            ctrl_pub = _resolve_control_pubkey(os.environ, run_object_path=ro_path) if ro_path else None
            head_provider = (
                OA.make_store_head_log_head_provider(store, ro, control_pubkey=ctrl_pub)
                if OA.is_enabled(ro)
                else None
            )
            reader = (
                OA.OpenAdmissionStoreReader(
                    store, ro, partition=part, hwm_path=hwm_path, head_log_head_provider=head_provider,
                )
                if OA.is_enabled(ro)
                else None
            )
            self._oa_store = store
            self._oa_reader = reader
            self._oa_part = part
            self._oa_run_object = ro
            self._oa_hwm_path = hwm_path
            self._oa_head_provider = head_provider
            if lt_on:
                rp = S.Partition(str(ro["run_id"]), "relays")

                def _active_relays() -> dict[bytes, bytes]:
                    out: dict[bytes, bytes] = {}
                    rows, _ = store.range_prefix(rp.key("relay/"), page=256)
                    for row in rows:
                        try:
                            rec = S.RELAY_RECORD.decode(row.value)
                            if rec.get("status") == "active":
                                peer = bytes(rec["peer_id"])
                                out[peer] = _ids.pubkey_from_peer_id(peer)
                        except Exception:
                            continue
                    return out

                adm_store = _LT.LearnerAdmissionStore(store, ro)
                lv = _LT.LearnerAuthVerifier(
                    store,
                    ro,
                    active_relays=_active_relays,
                    admission_store=adm_store,
                )
                lv.start_cache()
                self._learner_verifier = lv
            if dyn_roster:
                from mesh.control import trunk_authority as _TA_dyn
                from mesh.runtime.trunk_syncer.dynamic_roster import DEFAULT_MAX_TOKENS_PER_STEP, DynamicRosterTracker
                _dyn_mtps = _TA_dyn.sealed_max_tokens_per_step(ro) or DEFAULT_MAX_TOKENS_PER_STEP
                tracker = DynamicRosterTracker.from_open_admission(
                    ro,
                    store,
                    partition=part,
                    poll_interval_s=self.cfg.admission_poll_s,
                    store_grace_s=self.cfg.admission_store_grace_s,
                    default_max_tokens_per_step=int(_dyn_mtps),
                    reader=reader,
                )
                probe = tracker.poll_source(force=True)
                if not probe.get("store_ok", False):
                    raise HomeError(
                        f"dynamic_roster control store unreachable at startup: {tracker.last_store_error}"
                    )
                self.roster_tracker = tracker
            logger.info(
                "trunk home open-admission/ownership-epoch etcd reader enabled "
                "(run_id=%s dynamic_roster=%s learner_tier=%s ownership_epochs=%s)",
                ro["run_id"], dyn_roster, lt_on, own_on,
            )
        except HomeError:
            raise
        except Exception as exc:  # noqa: BLE001
            if lt_on:
                raise HomeError(f"trunk home two-tier LearnerAuthVerifier init failed: {exc}") from exc
            if dyn_roster:
                raise HomeError(f"dynamic_roster control-store init failed at startup: {exc}") from exc
            logger.warning("trunk home open-admission etcd init failed (fail-closed): %s", exc)
            self._oa_init_failed = str(exc)
            if not pre_syncer and getattr(self, "syncer", None) is not None:
                self.syncer.auto_admit_guard = lambda _nid, _inc: "open_admission_unavailable"

    def _attach_open_admission_guard(self) -> None:
        if getattr(self, "_learner_verifier", None) is not None and self._oa_run_object is not None:
            guard = HomeLearnerOfferVerifier(
                run_id=str(self._oa_run_object["run_id"]),
                run_object=self._oa_run_object,
                learner_verifier=self._learner_verifier,
                tier1_member_check=self._check_auto_admit_node,
            )
            self._home_offer_verifier = guard
            if self.update_guards is not None:
                guard.on_verified_identity = self.update_guards.register_verified_identity
            self.syncer.offer_auth_guard = guard.verify_offer
            # Auto-admit only after offer_auth_guard already authenticated the learner's proof.
            self.syncer.auto_admit_guard = None
            logger.info("trunk home two-tier independent LearnerAuthVerifier enabled (run_id=%s)", self._oa_run_object["run_id"])
            return
        if self.cfg.dynamic_roster and self.roster_tracker is not None:
            # DynamicRosterTracker verifies every offer against open_admission directly
            # (including silent-departure re-entry and fail-closed store grace). Membership is its
            # business; AUTHORSHIP is checked here: the signature over the offer, by the member's
            # recorded key.
            if self._oa_reader is not None:
                self.syncer.offer_auth_guard = self._check_dynamic_roster_offer
            return
        if self._oa_reader is not None:
            self.syncer.auto_admit_guard = self._check_auto_admit_envelope_node
            self.syncer.offer_auth_guard = self._check_open_admission_offer
        elif getattr(self, "_oa_init_failed", None):
            self.syncer.auto_admit_guard = lambda _nid, _inc: "open_admission_unavailable"
            self.syncer.offer_auth_guard = lambda _env, _pkts: "open_admission_unavailable"

    def _poll_ownership_epoch(self) -> dict | None:
        """Read verified ownership epoch chain from etcd so trunk home tracks live block owners."""
        if getattr(self, "_oa_store", None) is None or getattr(self, "_oa_run_object", None) is None:
            return None
        try:
            from mesh.control import members as M, schema as S
            from mesh.control.ownership_epoch import (
                dynamic_ownership_epochs_enabled,
                read_verified_epoch_chain,
            )
            from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey

            if not dynamic_ownership_epochs_enabled(self._oa_run_object):
                return None
            chain, _rev = read_verified_epoch_chain(
                self._oa_store, self._oa_run_object, previous=self._active_ownership_epoch
            )
            if not chain:
                return None
            ep = chain[-1]
            self._active_ownership_epoch = ep
            owner_pids = {str(b["writer_pid"]) for b in ep.blocks if b["state"] == "ACTIVE"}
            owner_nids: set[int] = set()
            if self._oa_part is not None:
                for pid in owner_pids:
                    row, _ = self._oa_store.get(self._oa_part.key(S.rest("part", pid)))
                    if row is None:
                        continue
                    pdoc = M.PARTICIPANT_RECORD.decode(row.value)
                    pub = pdoc.get("node_pubkey")
                    if isinstance(pub, (bytes, bytearray)) and len(pub) == 32:
                        owner_nids.add(node_id_for_pubkey(bytes(pub)))
            self._epoch_owner_node_ids = frozenset(owner_nids)
            return {"epoch": int(ep.epoch), "owner_node_ids": sorted(owner_nids), "owner_pids": sorted(owner_pids)}
        except Exception as exc:  # noqa: BLE001
            logger.debug("trunk home ownership epoch poll error: %s", exc)
            return None

    def _check_offer_author(self, env: Any, packets: Any, *, member_row: bool = True) -> str | None:
        """Open admission without the learner tier: the home checks the author's signature over the
        offer and that the signing key is the recorded key of a live, admitted, unrevoked member. A
        relay is trusted for availability, not for authorship: what it stored is not evidence."""
        ro = getattr(self, "_oa_run_object", None) or {}
        from mesh.guards.grant_citation import scalars_bound as _scalars_bound
        reason, who = verify_offer_author_signature(
            env, packets or {}, getattr(env, "_learner_auth", None),
            run_id=str(ro.get("run_id", getattr(getattr(self, "cfg", None), "run_id", ""))),
            now_ms=int(time.time_ns() // 1_000_000), max_skew_s=300.0,
            require_bound_scalars=bool(_scalars_bound(ro)),
        )
        if reason is not None:
            return reason
        if member_row:
            refusal = self._check_auto_admit_node(who["node_id"], who["incarnation"], pubkey=who["pub"])
            if refusal is None:
                # The roster guard is asked later about (node, ENVELOPE incarnation). The envelope's incarnation
                # is the trunk layer's (a learner restored from a local checkpoint keeps it); the member row
                # carries the PARTICIPANT incarnation, which the signed author header states and which was
                # just found live. Remembered per node and envelope incarnation, for the guard below.
                verified = getattr(self, "_oa_verified_participant_inc", None)
                if verified is None:
                    verified = self._oa_verified_participant_inc = {}
                verified[(int(who["node_id"]), int(getattr(env, "incarnation", who["incarnation"])))] = int(who["incarnation"])
            return refusal
        # Dynamic roster: membership and liveness are the roster tracker's (it reads the admission
        # records, a learner there may have no participant row). Here: the signing key is the key a
        # validator quorum admitted under this participant id (a full hash of the key), not revoked.
        oa_reader = getattr(self, "_oa_reader", None)
        if oa_reader is None:
            return "open_admission_unavailable"
        try:
            if oa_reader.is_revoked(who["pid"], who["incarnation"]):
                return "revoked"
            if not oa_reader.is_admitted(who["pid"], who["incarnation"], node_pubkey=who["pub"]):
                return "unadmitted"
            if self._member_is_fenced(who["pid"], who["incarnation"]):
                return "fenced"
        except Exception as exc:  # noqa: BLE001
            logger.warning("open-admission author check error for n%d: %s", who["node_id"], exc)
            return "open_admission_unavailable"
        # Every check passed: only now do the update guards learn which participant this node is
        # (grant records name the participant; without the link no grant this learner cites is its own).
        if getattr(self, "update_guards", None) is not None:
            self.update_guards.register_verified_identity(who["pid"], who["node_id"])
        return None

    def _member_is_fenced(self, pid: str, incarnation: int, *, revision: int | None = None) -> bool:
        """True when the control store holds ``fence/<pid>/<incarnation>``: the control plane fenced
        this incarnation (session loss, supersession, retirement, death, leave). The member's row can
        still say ``live`` then, and a relay is not trusted to have looked: the home reads the row
        itself, as the relay does (``RelayTrunkAuthVerifier``). A store that cannot be read raises
        (the callers refuse the offer as ``open_admission_unavailable``)."""
        from mesh.control import schema as S

        oa_store = getattr(self, "_oa_store", None)
        oa_part = getattr(self, "_oa_part", None)
        if oa_store is None or oa_part is None:
            raise RuntimeError("no control store to read the fence row from")
        key = oa_part.key(S.rest("fence", str(pid), int(incarnation)))
        row, _rev = oa_store.get(key) if revision is None else oa_store.get(key, revision=revision)
        return row is not None

    def _check_dynamic_roster_offer(self, env: Any, packets: Any) -> str | None:
        return self._check_offer_author(env, packets, member_row=False)

    def _check_open_admission_offer(self, env: Any, packets: Any) -> str | None:
        if getattr(self, "_oa_fail_closed", False):
            return getattr(self, "_oa_fail_closed_reason", "") or "open_admission_fail_closed"
        oa_reader = getattr(self, "_oa_reader", None)
        if oa_reader is None:
            return None
        try:
            oa_reader.verify_log_integrity()
        except Exception as exc:  # noqa: BLE001
            from mesh.wire.status import DynError, DynStatus as D
            if isinstance(exc, DynError) and exc.status == D.REFUSED_DIGEST:
                logger.error("ALARM trunk home offer refused on open-admission log rollback/tamper: %s", exc)
                self._oa_fail_closed = True
                self._oa_fail_closed_reason = "open_admission_log_rollback"
                return "open_admission_log_rollback"
            grace_s = float(getattr(getattr(self, "cfg", None), "admission_store_grace_s", 30.0))
            last_ok = float(getattr(self, "_oa_last_healthy_at", 0.0))
            if last_ok > 0 and (time.monotonic() - last_ok) > grace_s:
                logger.error("ALARM trunk home offer refused: open-admission store unreadable past grace %.1fs: %s", grace_s, exc)
                self._oa_fail_closed = True
                self._oa_fail_closed_reason = "open_admission_store_unavailable"
                return "open_admission_store_unavailable"
        return self._check_offer_author(env, packets)

    def _check_auto_admit_envelope_node(self, node_id: int, incarnation: int) -> str | None:
        """The syncer's roster guard without the learner tier: ``incarnation`` is the offer ENVELOPE's. The
        member row is judged under the participant incarnation the author check verified for this node and
        envelope incarnation (see ``_check_offer_author``); with none on record, under the envelope's, as
        before. Without this a home that starts after a learner's restart (participant incarnation 2, trunk
        incarnation 1 from its checkpoint) refuses that learner ``not_live`` for good."""
        verified = getattr(self, "_oa_verified_participant_inc", None) or {}
        return self._check_auto_admit_node(int(node_id), int(verified.get((int(node_id), int(incarnation)), incarnation)))

    def _check_auto_admit_node(self, node_id: int, incarnation: int, *, pubkey: bytes | None = None) -> str | None:
        """``pubkey``: the key that signed the offer. Node ids are 31 bits of a hash, so a second key
        with a member's node id can be found by search: the signing key must equal the recorded one."""
        if getattr(self, "_oa_fail_closed", False):
            return getattr(self, "_oa_fail_closed_reason", "") or "open_admission_fail_closed"
        oa_reader = getattr(self, "_oa_reader", None)
        oa_store = getattr(self, "_oa_store", None)
        oa_part = getattr(self, "_oa_part", None)
        if oa_reader is None or oa_store is None or oa_part is None:
            return None
        try:
            from mesh.control import members as M, open_admission as OA, schema as S
            from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey
            nid_int = int(node_id)
            nid_cache = getattr(self, "_oa_nid_to_pid", None)
            if nid_cache is None:
                nid_cache = {}
                self._oa_nid_to_pid = nid_cache
            cached_pid = nid_cache.get(nid_int)
            pdoc = None
            rev = None
            if cached_pid is not None:
                row, rev = oa_store.get(oa_part.key(S.rest("part", cached_pid)))
                if row is not None:
                    cand = M.PARTICIPANT_RECORD.decode(row.value)
                    pub = cand.get("node_pubkey")
                    if isinstance(pub, (bytes, bytearray)) and len(pub) == 32 and node_id_for_pubkey(bytes(pub)) == nid_int:
                        pdoc = cand
            if pdoc is None:
                now_scan = time.monotonic()
                last_scan = float(getattr(self, "_oa_last_part_scan", 0.0))
                if (now_scan - last_scan) >= 2.0 or not nid_cache:
                    self._oa_last_part_scan = now_scan
                    from mesh.control import open_admission as _OA_pfx
                    rows, rev = _OA_pfx.store_prefix(oa_store, oa_part.key("part/"))
                    for row in rows:
                        cand = M.PARTICIPANT_RECORD.decode(row.value)
                        pub = cand.get("node_pubkey")
                        if not isinstance(pub, (bytes, bytearray)) or len(pub) != 32:
                            continue
                        cand_nid = node_id_for_pubkey(bytes(pub))
                        nid_cache[cand_nid] = str(cand["participant_id"])
                        if cand_nid == nid_int:
                            pdoc = cand
            if pdoc is None:
                return "unadmitted"
            pub = bytes(pdoc["node_pubkey"])
            pid = str(pdoc["participant_id"])
            if pubkey is not None and bytes(pubkey) != pub:
                return "author_key_mismatch"
            if oa_reader.is_revoked(pid, incarnation, revision=rev):
                return "revoked"
            if pdoc.get("status") != "live" or int(pdoc.get("incarnation", 0)) != int(incarnation):
                return "not_live"
            if not oa_reader.is_admitted(pid, incarnation, node_pubkey=pub, revision=rev):
                return "unadmitted"
            if self._member_is_fenced(pid, int(incarnation), revision=rev):
                return "fenced"
            # update_guards hook (grant records name the participant): only after EVERY check above
            # passed. A revoked, dead, unadmitted or fenced member is never linked to its node id.
            if getattr(self, "update_guards", None) is not None:
                self.update_guards.register_verified_identity(pid, nid_int)
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("open-admission auto-admit guard error for n%d: %s", node_id, exc)
            return "open_admission_unavailable"

    def _poll_open_admission_revocations(self) -> None:
        oa_reader = getattr(self, "_oa_reader", None)
        oa_store = getattr(self, "_oa_store", None)
        oa_part = getattr(self, "_oa_part", None)
        if oa_store is None or oa_part is None:
            return
        now = time.monotonic()
        if now - getattr(self, "_last_oa_poll", 0.0) < 2.0:
            return
        self._last_oa_poll = now
        self._poll_ownership_epoch()
        if oa_reader is None:
            return
        evicted = getattr(self, "_oa_evicted_nodes", None)
        if evicted is None:
            evicted = set()
            self._oa_evicted_nodes = evicted
        try:
            from mesh.control import members as M, open_admission as OA, schema as S
            from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey
            revoked = oa_reader.list_revoked_participants()
            self._oa_last_healthy_at = now
            self._oa_fail_closed = False
            self._oa_fail_closed_reason = ""
            nid_cache = getattr(self, "_oa_nid_to_pid", None)
            if nid_cache is None:
                nid_cache = {}
                self._oa_nid_to_pid = nid_cache
            pid_to_nid = {p: n for n, p in nid_cache.items()}
            for pid, rev_doc in revoked.items():
                nid = pid_to_nid.get(pid)
                if nid is None:
                    row, _ = oa_store.get(oa_part.key(S.rest("part", pid)))
                    if row is not None:
                        pdoc = M.PARTICIPANT_RECORD.decode(row.value)
                        pub = pdoc.get("node_pubkey")
                        if isinstance(pub, (bytes, bytearray)) and len(pub) == 32:
                            nid = node_id_for_pubkey(bytes(pub))
                            nid_cache[nid] = pid
                if nid is None:
                    admit_row, _ = oa_store.get(oa_part.key(OA.admit_key(pid)))
                    if admit_row is not None:
                        try:
                            adoc = OA.verify_admission_record(
                                admit_row.value, run_object=self._oa_run_object, participant_id=pid, check_expiry=False,
                            )
                            nid = node_id_for_pubkey(bytes(adoc["node_pubkey"]))
                            nid_cache[nid] = pid
                        except Exception:
                            pass
                if nid is not None:
                    min_inc = int(rev_doc.get("min_incarnation", 1))
                    if nid not in evicted:
                        with self._lock:
                            self.syncer.revoke_node(nid, min_incarnation=min_inc)
                            logger.warning(
                                "trunk home revoked open-admission node n%d (%s, min_inc=%d, reason=%s)",
                                nid, pid[:12], min_inc, rev_doc.get("reason", "revoked"),
                            )
                        evicted.add(nid)
        except Exception as exc:  # noqa: BLE001
            from mesh.wire.status import DynError, DynStatus as D
            if isinstance(exc, DynError) and exc.status == D.REFUSED_DIGEST:
                logger.error("ALARM trunk home open-admission log rollback/tamper detected: %s", exc)
                self._oa_fail_closed = True
                self._oa_fail_closed_reason = "open_admission_log_rollback"
            else:
                grace_s = float(getattr(getattr(self, "cfg", None), "admission_store_grace_s", 30.0))
                last_ok = float(getattr(self, "_oa_last_healthy_at", 0.0))
                unreadable_s = (now - last_ok) if last_ok > 0 else 0.0
                logger.error(
                    "ALARM trunk home open-admission revocation poll error (unreadable=%.1fs grace=%.1fs): %s",
                    unreadable_s, grace_s, exc,
                )
                if last_ok > 0 and unreadable_s >= grace_s:
                    self._oa_fail_closed = True
                    self._oa_fail_closed_reason = "open_admission_store_unavailable"

    # -- owner assignment -> roster roles (B5 live promotion) ---------------

    def poll_assignment(self, now: float | None = None) -> dict | None:
        """Read the relay's ACTIVE owner assignment (rate-limited by
        MESH_TRUNK_ASSIGNMENT_POLL_S) and, on a NEW revision, re-role the
        syncer roster: holders of live checkpoint slots are owners (weight
        1), everyone else a learner. update_roster takes effect for offers
        admitted after the call — the next window boundary. Returns the
        applied {revision, owners} or None when nothing changed."""
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21, J §8.8 mount
        if self.cfg.assignment_poll_s <= 0:
            return None
        now = time.monotonic() if now is None else float(now)
        if now < self._assignment_next_poll:
            return None
        self._assignment_next_poll = now + float(self.cfg.assignment_poll_s)
        try:
            from mesh.runtime.backbone import backbone_pb2 as pb
            from mesh.runtime.owner_assignment import OwnerAssignment

            state = self.transport.stub().GetAssignment(
                pb.AssignmentQuery(run_id=self.cfg.run_id), timeout=10.0,
            )
            if not state.active_json:
                return None
            active = OwnerAssignment.from_json_dict(json.loads(state.active_json))
        except Exception as exc:  # noqa: BLE001 - relay hiccup: retry next poll
            self.last_error = f"assignment poll: {type(exc).__name__}: {exc}"
            return None
        if int(active.revision) <= int(self._assignment_revision):
            return None
        return self.apply_assignment(active)

    @staticmethod
    def _holders(active) -> set:
        return {int(node) for slot, node in active.checkpoint_slot_to_node if int(slot) not in active.retired_slot_set}

    def _lease_joiners(self) -> dict:
        """{node: row digest} of the joiner roster rows the lease THIS process last
        validated carried (mesh/runtime/start_line.note_roster_ack via the syncer's
        LaunchGate); {} without a start line or joiners."""
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21, J §8.8 mount
        from mesh.runtime.start_line import roster_ack

        ack = roster_ack() or {}
        return {int(k): str(v) for k, v in dict(ack.get("rows") or {}).items()}

    def _mass_throughput(self, throughput, active):
        """I10: ``throughput_with_assignment`` over the BASE classes (roster.json) -- every
        holder counts toward mass (a promoted spare-id joiner included); a spare that held a
        block before keeps mass only while it is still an admitted lease joiner; a spare that
        never held one keeps its sealed flag (plan learners are never cleared)."""
        from mesh.runtime.assignment_views import throughput_with_assignment

        held = self.__dict__.setdefault("_ever_held", set())
        admitted = frozenset(set(self._lease_joiners()) & held)
        never_held = {int(n) for n in self.spares} - held
        derived = throughput_with_assignment(throughput, active, spares=set(self.spares) - never_held,
                                             admitted=admitted)
        # the caller commits ``admitted`` as _mass_admitted only after update_roster succeeded
        self._pending_mass_admitted = admitted
        return derived

    def _commit_mass(self) -> None:
        self._mass_admitted = self.__dict__.pop("_pending_mass_admitted", self.__dict__.get("_mass_admitted", frozenset()))

    def apply_assignment(self, active) -> dict:
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21, J §8.8 mount
        from mesh.runtime.assignment_views import roster_with_assignment

        learner_weights = [float(m.weight) for m in self.roster.values() if not m.owner]
        learner_weight = min(learner_weights) if learner_weights else 0.0
        roster = roster_with_assignment(self.roster, active, learner_weight=learner_weight)
        self.__dict__.setdefault("_ever_held", set()).update(self._holders(active))
        throughput = self._mass_throughput(self.throughput, active)
        with self._lock:
            w_full = self.syncer.update_roster(roster, throughput=throughput, live_seed_exclude=self.spares)
        self._commit_mass()
        self.roster = roster
        self._assignment_active = active
        self._assignment_revision = int(active.revision)
        owners = sorted(int(n) for n, m in roster.items() if m.owner)
        out = {"revision": int(active.revision), "owners": owners, "w_full": w_full,
               "mass": sorted(int(n) for n, k in throughput.items() if k.active_for_mass)}
        logger.info("owner_assignment_roster_applied=%s", json.dumps(out, sort_keys=True))
        return out

    def publish_roster_ack(self, now: float | None = None) -> dict | None:
        """D3' prepare acknowledgement of this HOME (consumed by the coordinator's joiner-adopter
        gate through ops/fleet/start_line.RosterAckCollector): {node: joiner_row_digest} for every
        joiner row of the lease this process validated that this home can make an OWNER -- the
        node is a sealed spare of roster.json with a throughput class and the home follows the
        relay's ACTIVE assignment (MESH_TRUNK_ASSIGNMENT_POLL_S > 0; without it an adopter would
        stay ``owner=false`` here forever, so nothing is acknowledged). Recomputed every poll
        interval; a daemon thread publishes it as a presence row (``heartbeat-rhome.json`` in the
        start-line directory, the exact liveness contract of the frozen start-line READ program:
        pid + incarnation + boot id + a heartbeat younger than 10 s), so the coordinator reads it
        through the existing restricted transport and a dead home acknowledges nothing. A former
        holder whose lease row disappears loses its mass here too."""
        if not self.cfg.start_line_dir or self.cfg.assignment_poll_s <= 0 or not self._joiner_ownership():
            return None
        now = time.monotonic() if now is None else float(now)
        if now < self.__dict__.get("_ack_next", 0.0):
            return None
        self._ack_next = now + max(5.0, min(15.0, float(self.cfg.assignment_poll_s)))
        joiners = self._lease_joiners()
        if (self._assignment_active is not None
                and frozenset(set(joiners) & self.__dict__.setdefault("_ever_held", set()))
                != self.__dict__.get("_mass_admitted", frozenset())):
            try:
                throughput = self._mass_throughput(self.throughput, self._assignment_active)
                with self._lock:
                    self.syncer.update_roster(self.roster, throughput=throughput, live_seed_exclude=self.spares)
                self._commit_mass()
            except Exception as exc:  # noqa: BLE001 - retried next interval (_mass_admitted unchanged)
                self.last_error = f"roster ack mass refresh: {type(exc).__name__}: {exc}"
                # W_full does not reflect the lease roster yet: acknowledge nothing until it does
                self.roster_ack = {}
                self._ack_next = 0.0
                return None
        if not self._gate_accepting():
            # the home's LaunchGate holds: it accepts no lease now, so it acknowledges nothing
            self.roster_ack = {}
            return None
        rows = {str(n): d for n, d in sorted(joiners.items())
                if n in self.spares and n in self.throughput and n in self.roster}
        try:
            from mesh.runtime.start_line import digest

            if self.__dict__.get("_ack_plan_sha256") is None:
                plan = json.loads((Path(self.cfg.start_line_dir) / "plan.json").read_text())
                self._ack_plan_sha256 = digest(plan)
        except Exception as exc:  # noqa: BLE001 - no plan yet = no ack (the joiner stays ineligible)
            self.last_error = f"roster ack: {type(exc).__name__}: {exc}"
            return None
        doc = {"schema": ROSTER_ACK_SCHEMA, "plan_sha256": self._ack_plan_sha256,
               "home": str(self.cfg.self_relay), "rows": rows}
        self.roster_ack = doc
        self._ensure_ack_heartbeat()
        return doc

    ACK_GATE_FRESH_S = 30.0

    def _joiner_ownership(self) -> bool:
        """The plan opts into D3' join-world ownership (never in v13: the failover profile
        seals ``owner_loss.joiner_ownership: false``). Without it no joiner can be named, so
        the home publishes no acknowledgement at all (no ack thread, no presence row)."""
        cached = self.__dict__.get("_ack_ownership")
        if cached is None:
            try:
                from mesh.runtime.start_line import joiner_ownership_enabled

                plan = json.loads((Path(self.cfg.start_line_dir) / "plan.json").read_text())
                cached = self._ack_ownership = bool(joiner_ownership_enabled(plan))
            except (OSError, ValueError):
                return False          # no plan yet: nothing to acknowledge (re-read next pass)
        return bool(cached)

    def _gate_accepting(self) -> bool:
        """This home's LaunchGate (TrunkSyncer, MESH_START_LINE_DIR) ACCEPTED a lease at its last
        check and that check is recent (ACK_GATE_FRESH_S): a home whose loop stops checking (a
        stalled tick, a lost trunk lease that returns before the gate, a checkpoint wave) stops
        acknowledging within that bound; a refusal withdraws at once (lease_sequence None)."""
        gate = getattr(getattr(self, "syncer", None), "_launch_gate", None)
        if gate is None or getattr(gate, "lease_sequence", None) is None:
            return False
        accepted = getattr(gate, "accepted_at", None)
        if accepted is None or not 0.0 <= time.monotonic() - float(accepted) <= self.ACK_GATE_FRESH_S:
            return False
        # the home has APPLIED the owner assignment the accepted lease names (a revision it
        # has not installed yet means its roles/mass may still be the previous holders')
        wanted = getattr(gate, "accepted_assignment_revision", None)
        if wanted is not None and int(wanted) > max(0, int(self.__dict__.get("_assignment_revision", -1))):
            return False
        return True

    def _mass_current(self) -> bool:
        """The applied trunk mass reflects the lease roster this process holds now (the
        former holders that are still admitted lease joiners)."""
        from mesh.runtime.start_line import roster_ack

        current = {int(k) for k in dict((roster_ack() or {}).get("rows") or {})}
        held = self.__dict__.get("_ever_held", set())
        return frozenset(current & held) == self.__dict__.get("_mass_admitted", frozenset())

    def ack_heartbeat_row(self) -> dict | None:
        """The presence row the ack heartbeat writes: None before the first ack, when the
        gate holds (the process-wide ack is withdrawn by LaunchGate.check itself) or when
        the home loop stalled."""
        doc = self.__dict__.get("roster_ack") or None
        if not doc or not self._gate_accepting():
            return None
        if self._assignment_active is not None and not self._mass_current():
            self._ack_next = 0.0          # the home loop refreshes the mass at its next pass
            return None
        from mesh.runtime.start_line import roster_ack

        current = {str(k): str(v) for k, v in dict((roster_ack() or {}).get("rows") or {}).items()}
        doc = dict(doc, rows={n: d for n, d in doc["rows"].items() if current.get(n) == d})
        from mesh.runtime.boot_identity import boot_id
        from mesh.runtime.start_line import process_incarnation

        return dict(doc, pid=os.getpid(), incarnation=process_incarnation(), boot_id=boot_id(),
                    heartbeat_monotonic=time.monotonic())

    def write_ack_heartbeat(self) -> bool:
        """Renew the presence row, or REMOVE it (the coordinator's READ then sees no ack at
        once instead of after the 10 s liveness window)."""
        path = Path(self.cfg.start_line_dir) / ROSTER_ACK_HEARTBEAT
        row = self.ack_heartbeat_row()
        if row is None:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            return False
        from mesh.runtime.start_line import atomic_json

        atomic_json(path, row, durable=False)
        return True

    def _ensure_ack_heartbeat(self) -> None:
        if self.__dict__.get("_ack_heartbeat") is not None:
            return

        def beat():
            stop = self.__dict__.get("_stop")
            while stop is None or not stop.is_set():
                try:
                    self.write_ack_heartbeat()
                except Exception as exc:  # noqa: BLE001 - a stale row simply stops acknowledging
                    self.last_error = f"roster ack heartbeat: {type(exc).__name__}: {exc}"
                time.sleep(2.0)

        self._ack_heartbeat = threading.Thread(target=beat, daemon=True, name="home-roster-ack")
        self._ack_heartbeat.start()

    # -- lifecycle -----------------------------------------------------------

    def _ensure_token(self) -> str:
        path = Path(self.cfg.state_dir) / CONTROL_TOKEN_FILE
        try:
            token = path.read_text(encoding="utf-8").strip()
            if token:
                return token
        except OSError:
            pass
        token = secrets.token_hex(16)
        tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(token + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        return token

    def start(self) -> int | None:
        self.term = self.syncer.start()
        logger.info("home %s started: fragments=%s term=%s origin=%s", self.cfg.self_relay, self.fragments,
                    self.term, self.origin)
        return self.term

    def _views_for_fragment(self, fid: int):
        block = int(getattr(self.syncer_cfg, "block_size", self.manifest.get("block_size", 4096)))
        bits = int(getattr(self.syncer_cfg, "value_bits", self.manifest.get("value_bits", 4)))
        return gm.class_views_of(self.manifest, int(fid), block_size=block, value_bits=bits)

    def _genesis_state_for_fragment(self, fid: int):
        from mesh.runtime.trunk_syncer.syncer import FragmentSyncState
        p = int(fid)
        digests = gm.manifest_digests(self.manifest)
        pub = gm.load_pub(self.manifest, p, verify=True)
        layout = gm.layout_of(self.manifest, p)
        views_p = self._views_for_fragment(p)
        return FragmentSyncState.genesis(p, pub, classes=layout.classes, digest=digests[p], views=views_p)

    def apply_home_map(
        self,
        new_map: Mapping[int, str],
        *,
        epoch: int | None = None,
        immediate: bool = False,
    ) -> dict[str, Any]:
        """Rebalance owned fragments on a running Home cleanly at round boundaries.

        - Departing fragments with NO admitted offers in an open round are
          checkpointed and detached immediately.
        - Departing fragments with admitted offers in an open round are staged
          via ``syncer.stage_fragment_removal(p)`` so the open round commits
          normally and detaches at the exact round boundary (zero lost offers).
        - Arriving fragments replay via ``prepare_adopt_fragment_from_transport``
          OUTSIDE ``self._lock`` and attach inside ``self._lock``; failures log
          at WARNING/ERROR and emit a syncer alarm with bounded retries.
        """
        from mesh.runtime.trunk_syncer.syncer import prepare_adopt_fragment_from_transport

        normalized = {int(k): str(v) for k, v in new_map.items()}
        desired = sorted(p for p, ep in normalized.items() if ep == self.cfg.self_relay)
        removed: list[int] = []
        deferred: list[int] = []
        adopted: list[int] = []
        failed_adopt: dict[int, str] = {}
        ep_key = int(epoch) if epoch is not None else int(getattr(self, "_home_map_epoch", 0))
        if not hasattr(self, "_pending_home_removals"):
            self._pending_home_removals = set()
        if not hasattr(self, "_adopt_failures"):
            self._adopt_failures = {}

        with self._lock:
            current = set(self.fragments)
            desired_set = set(desired)
            to_remove = sorted(current - desired_set)
            to_adopt = sorted(desired_set - current)
            for p in to_remove:
                if not immediate and self.syncer.has_open_offers(p):
                    self.syncer.stage_fragment_removal(p)
                    self._pending_home_removals.add(p)
                    deferred.append(p)
                else:
                    self.syncer.remove_fragment(p, checkpoint_first=True, allow_abandon=bool(immediate))
                    self._pending_home_removals.discard(p)
                    self.fragments = [f for f in self.fragments if f != p]
                    removed.append(p)
            # Cancel any pending removal if a fragment was re-assigned back to us
            for p in desired_set:
                if p in self._pending_home_removals:
                    self._pending_home_removals.discard(p)
                    self.syncer._pending_removals.discard(p)

        # Replay arriving fragments OUTSIDE self._lock so live ticks are never stalled
        prepared: list[tuple[int, Any, Any, int]] = []
        for p in to_adopt:
            fails = self._adopt_failures.get((ep_key, p), 0)
            try:
                views_p = self._views_for_fragment(p)
                genesis_st = self._genesis_state_for_fragment(p)
                st_p, since_seq_p = prepare_adopt_fragment_from_transport(
                    self.syncer,
                    p,
                    views=views_p,
                    genesis_state=genesis_st,
                )
                prepared.append((p, st_p, views_p, since_seq_p))
            except Exception as exc:  # noqa: BLE001
                self._adopt_failures[(ep_key, p)] = fails + 1
                failed_adopt[p] = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "home %s failed to adopt fragment %d at epoch=%d (attempt %d): %s",
                    self.cfg.self_relay, p, ep_key, fails + 1, exc,
                )
                if hasattr(self.syncer, "_alarm"):
                    self.syncer._alarm(f"home_map_adopt_failed:f{p}:epoch={ep_key}:{exc}")

        with self._lock:
            for p, st_p, views_p, since_seq_p in prepared:
                if p in self.fragments:
                    continue
                self.syncer.add_fragment(
                    p,
                    st_p,
                    views=views_p,
                    since_seq=since_seq_p,
                    now=self.syncer._now(None),
                    accept_prior_terms=True,
                )
                self.views[p] = views_p
                self.service.setdefault(p, collections.deque(maxlen=SERVICE_WINDOW))
                self.close_reasons.setdefault(p, collections.Counter())
                self.recent.setdefault(p, collections.deque(maxlen=RECENT_WINDOW))
                self.origin[p] = "adopted"
                self.fragments = sorted(set(self.fragments) | {p})
                self._adopt_failures.pop((ep_key, p), None)
                adopted.append(p)
            self.cfg.home_map = normalized
            if epoch is not None and not failed_adopt and not deferred:
                self._home_map_epoch = max(self._home_map_epoch, int(epoch))
            if (adopted or removed or getattr(self.syncer, "lease_lost", False)) and self.fragments and hasattr(self.syncer, "_acquire_lease"):
                try:
                    self.syncer._lease_terminal = False
                    self.syncer._lease_failures = 0
                    self.syncer._lease_retry_at = 0.0
                    self.syncer._acquire_lease(self.syncer._now(None))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("home %s lease refresh after rebalance deferred: %s", self.cfg.self_relay, exc)
        if removed or deferred or adopted or failed_adopt:
            logger.info(
                "home %s rebalanced: adopted=%s removed=%s deferred=%s failed=%s fragments=%s",
                self.cfg.self_relay, adopted, removed, deferred, failed_adopt, self.fragments,
            )
        return {
            "adopted": adopted,
            "removed": removed,
            "deferred": deferred,
            "failed_adopt": failed_adopt,
            "fragments": list(self.fragments),
        }

    def handoff_fragments(
        self,
        fragment_ids: Sequence[int],
        *,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        """Clean two-phase handoff for planned fragment moves BEFORE the signed home map flips.

        Stages each departing fragment owned by this home, waits up to ``timeout_s`` for
        any open round with admitted offers to finish at its round boundary (while this
        home's relay still accepts its final commit and departure checkpoint + replication),
        and detaches every fragment that reaches a clean boundary. Never abandons an open
        round with admitted offers.
        """
        targets = sorted({int(p) for p in fragment_ids})
        if not hasattr(self, "_pending_home_removals"):
            self._pending_home_removals = set()
        detached: list[int] = []
        pending: list[int] = []
        timed_out = False
        # Compute deadline BEFORE acquiring self._lock so a blocked handoff call
        # never detaches fragments AFTER the caller's HTTP timeout has already elapsed.
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        # Signal any in-progress tick to yield right after its current fragment close
        # so handoff acquires self._lock promptly even at full 56M-param launch shape.
        self.syncer._handoff_yield = True
        try:
            rem = max(0.0, deadline - time.monotonic())
            if not self._lock.acquire(timeout=rem):
                timed_out = True
                pending = list(targets)
            else:
                try:
                    owned_targets = [p for p in targets if p in self.fragments]
                    if time.monotonic() >= deadline and float(timeout_s) > 0.0:
                        timed_out = True
                        pending = list(owned_targets)
                    else:
                        # Atomic all-or-nothing per handoff call: stage EVERY owned target
                        # first and detach ONLY once ALL owned targets reach a clean round
                        # boundary. If any target times out, ALL are unstaged and ZERO are
                        # orphaned (never half-detached while caller refuses to flip map).
                        open_now = [p for p in owned_targets if self.syncer.has_open_offers(p)]
                        if not open_now:
                            for p in owned_targets:
                                self.syncer.remove_fragment(p, checkpoint_first=True)
                                self._pending_home_removals.discard(p)
                                self.fragments = [f for f in self.fragments if f != p]
                                detached.append(p)
                        else:
                            for p in owned_targets:
                                self.syncer.stage_fragment_removal(p)
                                pending.append(p)
                finally:
                    self._lock.release()
            while pending and not timed_out and time.monotonic() < deadline:
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
                if time.monotonic() >= deadline:
                    break
                rem = max(0.0, deadline - time.monotonic())
                if rem <= 0.0:
                    break
                if self._lock.acquire(timeout=rem):
                    try:
                        # Re-check deadline AFTER acquiring _lock (Review F8): never
                        # detach fragments after the caller's handoff deadline has elapsed.
                        if time.monotonic() >= deadline - min(0.5, max(0.0, float(timeout_s) * 0.1)):
                            timed_out = True
                            break
                        still_open = [p for p in pending if p in self.fragments and self.syncer.has_open_offers(p)]
                        if not still_open:
                            for p in list(pending):
                                if p in self.fragments:
                                    self.syncer.remove_fragment(p, checkpoint_first=True)
                                    self.fragments = [f for f in self.fragments if f != p]
                                self._pending_home_removals.discard(p)
                                detached.append(p)
                            pending.clear()
                    finally:
                        self._lock.release()
            if pending:
                timed_out = True
                # Unstage every pending target so none silently detach after the caller
                # aborts and refuses to flip the signed home map.
                if self._lock.acquire(timeout=2.0):
                    try:
                        for p in pending:
                            self._pending_home_removals.discard(p)
                            if hasattr(self.syncer, "unstage_fragment_removal"):
                                self.syncer.unstage_fragment_removal(p)
                    finally:
                        self._lock.release()
        finally:
            self.syncer._handoff_yield = False
        detached = sorted(set(detached))
        logger.info(
            "home %s handoff_fragments: requested=%s detached=%s pending=%s timed_out=%s remaining=%s",
            self.cfg.self_relay, targets, detached, pending, timed_out, self.fragments,
        )
        return {
            "detached": detached,
            "pending": sorted(pending),
            "timed_out": timed_out,
            "fragments": list(self.fragments),
        }

    def _complete_pending_removals(self, *, deadline: float | None = None) -> list[int]:
        """Finish any round-boundary fragment removals whose open round has now closed."""
        pending = getattr(self, "_pending_home_removals", None)
        if not pending:
            return []
        detached: list[int] = []
        if deadline is not None:
            rem = max(0.0, deadline - time.monotonic())
            if rem <= 0.0 or not self._lock.acquire(timeout=rem):
                return []
        else:
            self._lock.acquire()
        try:
            if deadline is not None and time.monotonic() >= deadline:
                return []
            for p in sorted(list(self._pending_home_removals)):
                if p not in self.fragments:
                    self._pending_home_removals.discard(p)
                    continue
                if not self.syncer.has_open_offers(p):
                    self.syncer.remove_fragment(p, checkpoint_first=True)
                    self._pending_home_removals.discard(p)
                    self.fragments = [f for f in self.fragments if f != p]
                    detached.append(p)
            if detached and self.fragments and getattr(self.syncer, "lease_lost", False) and hasattr(self.syncer, "_acquire_lease"):
                try:
                    self.syncer._lease_terminal = False
                    self.syncer._lease_failures = 0
                    self.syncer._lease_retry_at = 0.0
                    self.syncer._acquire_lease(self.syncer._now(None))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("home %s lease refresh after detach deferred: %s", self.cfg.self_relay, exc)
        finally:
            self._lock.release()
        if detached:
            logger.info(
                "home %s detached fragments at round boundary: %s (remaining=%s)",
                self.cfg.self_relay, detached, self.fragments,
            )
        return detached

    def _poll_home_map(self) -> None:
        """Watch and validator-quorum-verify ``/<run_id>/trunk/home_map`` when dynamic_homes is enabled."""
        if not getattr(self.cfg, "dynamic_homes", False):
            return
        store = getattr(self, "_oa_store", None)
        ro = getattr(self, "_oa_run_object", None)
        if store is None or ro is None:
            return
        now = time.monotonic()
        if now - getattr(self, "_last_home_map_poll", 0.0) < 2.0:
            return
        self._last_home_map_poll = now
        try:
            from mesh.runtime.trunk_home_map import verify_signed_home_map
            key = f"/{self.cfg.run_id}/trunk/home_map"
            row, _ = store.get(key)
            if row is None:
                return
            verified = verify_signed_home_map(
                bytes(row.value),
                run_object=ro,
                min_epoch=int(getattr(self, "_home_map_epoch", 0)) + 1,
                n_fragments=int(self.cfg.fragments),
            )
            epoch = int(verified["epoch"])
            res = self.apply_home_map(verified["home_map"], epoch=epoch)
            # Advance _home_map_epoch only once every assigned fragment is adopted and
            # every departing fragment has detached (never silently abandon failed adoption).
            if not res["failed_adopt"] and not res["deferred"]:
                self._home_map_epoch = max(self._home_map_epoch, epoch)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "epoch" in msg and "min_epoch" in msg:
                return
            logger.warning("home %s rejected dynamic home_map update: %s", self.cfg.self_relay, exc)
            if hasattr(self.syncer, "_alarm"):
                self.syncer._alarm(f"home_map_invalid:{exc}")

    def _halt_resume_control_store(self):
        """The control store the operator's resume statements are read from: the one this home already
        holds, else a client of the endpoints it was started with (the store's address is where this
        process runs, not a run parameter). None when the home has no control store."""
        if getattr(self, "_oa_store", None) is not None:
            return self._oa_store
        if self._halt_resume_store is None:
            eps_raw = os.environ.get("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", "").strip()
            if not eps_raw:
                return None
            from mesh.control.client import EtcdControlStore
            cid_hex = os.environ.get("MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID", "").strip()
            eps = [(e if "://" in e else f"http://{e}") for e in (x.strip() for x in eps_raw.split(",")) if e]
            self._halt_resume_store = EtcdControlStore(eps, timeout=2.0, expected_cluster_id=(int(cid_hex, 16) if cid_hex else None))
        return self._halt_resume_store

    def _poll_halt_resume(self) -> list:
        """Sealed halt_resume_pubkey: look for the operator's statement for each halted fragment (every 2 s;
        only while a fragment is halted). Called with the home lock held."""
        if getattr(self, "_halt_resume", None) is None:
            return []
        now = time.monotonic()
        if now - self._last_halt_resume_poll < 2.0:
            return []
        self._last_halt_resume_poll = now
        if not any(self.syncer.halted_info(p) is not None for p in self.syncer.fragments):
            return []
        try:
            store = self._halt_resume_control_store()
            if store is None and not getattr(self, "_halt_resume_no_store_said", False):
                self._halt_resume_no_store_said = True
                logger.warning("home %s holds a halted fragment and has no control store to read a resume statement from: "
                               "post the statement to this home's control endpoint (/resume)", self.cfg.self_relay)
            return poll_halt_resume(self.syncer, store, self.cfg.run_id, self._halt_resume_seen)
        except Exception as exc:  # noqa: BLE001 - a lease or store fault: tried again on the next poll
            logger.warning("home %s: resume of a halted fragment not done this tick: %s", self.cfg.self_relay, exc)
            return []

    def _poll_operator_pause(self) -> list:
        """Sealed operator_pause: read the run's pause row and write due pause records (every 2 s). Called
        with the home lock held."""
        if getattr(self, "_operator_pause", None) is None:
            return []
        now = time.monotonic()
        if now - self._last_operator_pause_poll < 2.0:
            return []
        self._last_operator_pause_poll = now
        try:
            store = self._halt_resume_control_store()
            if store is None and not getattr(self, "_operator_pause_no_store_said", False):
                self._operator_pause_no_store_said = True
                logger.warning("home %s seals operator_pause and has no control store to read the operator's statement "
                               "from: post it to this home's control endpoint (/operator_pause)", self.cfg.self_relay)
            return poll_operator_pause(self.syncer, store, self.cfg.run_id, self._operator_pause_seen)
        except Exception as exc:  # noqa: BLE001 - a lease or store fault: tried again on the next poll
            logger.warning("home %s: operator pause not handled this tick: %s", self.cfg.self_relay, exc)
            return []

    def submit_operator_pause(self, statement: Mapping[str, Any]) -> dict:
        """The control endpoint's way in (loopback peer and control token): the operator's pause or resume
        statement for the run, taken by THIS home only. A refusal is the syncer's (counted, logged)."""
        if getattr(self, "_operator_pause", None) is None:
            raise HomeError("this run does not seal legacy_trunk_home.operator_pause: nothing to pause")
        with self._lock:
            return {"operator_pause": self.syncer.arm_operator_pause(statement)}

    def submit_halt_resume(self, statement: Mapping[str, Any]) -> dict:
        """The control endpoint's way in (loopback peer and control token): the operator's statement for
        one halted fragment of THIS home. A refusal is the syncer's (counted, logged) and is raised."""
        if getattr(self, "_halt_resume", None) is None:
            raise HomeError("this run seals no operator key (legacy_trunk_home.halt_resume_pubkey): nothing to resume")
        with self._lock:
            rec = self.syncer.resume_halted(int(statement["fragment_id"]), statement)
            if rec is not None:
                self._note_record(rec)
                self.records_seen += 1
        return {"resumed": rec is not None, "fragment_id": int(statement["fragment_id"]),
                "version": (int(rec.version) if rec is not None else None)}

    def tick(self) -> list:
        t0 = time.monotonic()
        self._poll_home_map()
        with self._lock:
            if self._checkpoint_wave_worker is not None and self._checkpoint_wave_worker.tick(self.syncer):
                records = []
            elif getattr(self.syncer.loop_cfg, "parallel_fragment_close", False):
                records = self.syncer.tick(max_closes=0)
            elif getattr(self.cfg, "dynamic_homes", False) and len(self.fragments) > 1:
                # Narrow Home._lock hold time to at most 1 fragment close per tick
                # (Item 8): prevents 8-12 sequential launch-shape closes from holding
                # _lock for 200+ seconds and stalling failover map polling or handoff.
                records = self.syncer.tick(max_closes=1)
            else:
                records = self.syncer.tick()
            if getattr(self, "_halt_resume", None) is not None:
                records = list(records) + self._poll_halt_resume()
            if getattr(self, "_operator_pause", None) is not None:
                records = list(records) + self._poll_operator_pause()
            for rec in records:
                self._note_record(rec)
            self.records_seen += len(records)
            self.ticks += 1
        self._complete_pending_removals()
        self._refresh_status_snapshot()
        self.tick_s_window.append(time.monotonic() - t0)
        if time.monotonic() - getattr(self, "_last_period_poll", 0.0) >= 60:
            self._last_period_poll = time.monotonic()
            try:
                self.home_round_periods = self.transport.home_round_periods()
                for relay, period in self.home_round_periods.items():
                    if period.get("trailing"):
                        logger.warning("trunk_home_slow home=%s versions_per_hour=%s trails_fleet_median_gt_3pct",
                                       relay, period["versions_per_hour"])
            except Exception as exc:
                logger.debug("home round telemetry unavailable: %s", exc)
        return records

    def run(self, *, max_ticks: int | None = None) -> int:
        """The loop. Returns the exit code."""
        while not self._stop.is_set():
            if self._reload.is_set():
                self._reload.clear()
                self.reload_files()
            self.poll_assignment()
            if getattr(self, "update_guards", None) is not None:  # update guards hook: apply reference machine results between rounds
                self.update_guards.poll_reference_results(min_interval_s=1.0)
            self._poll_open_admission_revocations()
            self.publish_roster_ack()
            _tick_recs = []
            try:
                if not (self.loop_cfg.terminal_drain and self._finalize.is_set() and not self.finalized):
                    _tick_recs = self.tick()
            except Exception as exc:  # noqa: BLE001 - keep serving status; the loop retries
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.exception("tick failed")
                if "stopped" in str(exc) or "call start() first" in str(exc):
                    return 2
            if self._finalize.is_set() and not self.finalized:
                try:
                    self.finalized = self.finalize()
                except Exception as exc:  # noqa: BLE001 - retried next tick
                    self.last_error = f"finalize: {type(exc).__name__}: {exc}"
                    logger.exception("finalize failed; retrying next tick")
            if max_ticks is not None and self.ticks >= max_ticks:
                break
            if not _tick_recs:
                self._stop.wait(max(0.0, self.cfg.tick_s - (self.tick_s_window[-1] if self.tick_s_window else 0.0)))
        return 0

    def finalize(self, timeout_s: float = 600.0) -> dict[int, str]:
        """FINAL seal of every home fragment; retried until every fragment
        is sealed or the timeout lapses."""
        if self.syncer.loop_cfg.terminal_drain:
            return self._finalize_terminal_drain(timeout_s)
        deadline = time.monotonic() + timeout_s
        last: Exception | None = None
        while time.monotonic() < deadline:
            with self._lock:
                try:
                    # All terminal producer intents precede this request. Drain
                    # already stored offers normally before the FINAL NOOP;
                    # otherwise finalize() drops the cohort in its FINAL NOOP.
                    from mesh.runtime.trunk_syncer.admission import CloseDecision
                    now=self.syncer._now(None)
                    self.syncer._lease_tick(now)
                    for p in self.fragments:
                        if p in self.syncer._inflight and self.syncer._retry_inflight(p,now) is None:
                            raise HomeError('final drain has an in-flight publication')
                    self.syncer._ingest(now)
                    for p in self.fragments:
                        rnd=self.syncer._rounds[p]
                        if rnd is not None and (rnd.admitted or rnd.rejected):
                            clock=self.syncer._clocks[p]
                            decision=CloseDecision(reason='period',owners=sum(a.owner for a in rnd.admitted.values()),
                                cohort=len(rnd.admitted),grace_s=0,waited_s=max(0,now-clock.opened_at),period_s=clock.period_s)
                            self.syncer._close_round(p,decision,now)
                            if p in self.syncer._inflight:raise HomeError('final drain publication requires retry')
                    out = self.syncer.finalize()
                    for p in self.fragments:
                        recs = self.syncer.records(p)
                        if recs and recs[-1].final and p not in self.last_record:
                            self._note_record(recs[-1])
                    return {int(p): str(d) for p, d in out.items()}
                except Exception as exc:  # noqa: BLE001 - "retry finalize()" contract
                    last = exc
            time.sleep(min(2.0, self.cfg.tick_s))
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001
                last = exc
        raise HomeError(f"finalize did not complete in {timeout_s:.0f}s: {last}")

    def _finalize_terminal_drain(self, timeout_s: float) -> dict[int, str]:
        """Wait for the current and exactly one successor round, then seal.

        No ordinary tick runs here: it could close a successor prematurely,
        or publish a third UPDATE while another fragment is still draining.
        State survives retries of Home.finalize, including uncertain commits.
        """
        from mesh.runtime.trunk_syncer.admission import CloseDecision
        from mesh.runtime.trunk_syncer.wire import KIND_UPDATE

        s = self.syncer
        self._terminal_finalize_timeout_s = timeout_s
        with self._lock:
            if not hasattr(self, "_terminal_rounds"):
                now = s._now(None)
                # A pending non-final close already detached its round. A
                # sentinel lets reconciliation observe the replacement round.
                self._terminal_rounds = {
                    p: [0, s._rounds[p] if s._rounds[p] is not None else object(),
                        s._states[p].version, s._clocks[p].opened_at] for p in self.fragments
                    if (s._rounds[p] is not None
                        or (p in s._inflight and not s._inflight[p][0].final))
                    and not s._states[p].sealed and not s._states[p].stopped
                }
                hard = max((s._clocks[p].hard_close_s(s._deadline_roster(p, now))
                            for p in self._terminal_rounds), default=0.0)
                budget = s.loop_cfg.terminal_drain_wait_s or (2 * hard + 120.0)
                self._terminal_deadline = time.monotonic() + budget
                self._terminal_finalize_deadline = None
                self._terminal_timed_out = False
                self._terminal_last_update = {
                    p: max((r.version for r in s.records(p) if r.kind == KIND_UPDATE), default=0)
                    for p in self.fragments
                }
            elif (self._terminal_finalize_deadline is not None
                  and time.monotonic() >= self._terminal_finalize_deadline):
                # run() may retry after a FINAL commit failed. Give that retry
                # a fresh publication budget even if the fragment is sealed.
                self._terminal_finalize_deadline = time.monotonic() + timeout_s

        last = None
        while True:
            with self._lock:
                now = s._now(None)
                if not s.loop_cfg.terminal_drain_wait_s:
                    for p, (phase, _, _, opened_at) in self._terminal_rounds.items():
                        clock = s._clocks[p]
                        hard = clock.hard_close_s(s._deadline_roster(p, now))
                        remaining = opened_at + hard - now
                        # Ratchet measured hard-close durations from phase
                        # entry; same-version replacements never renew it.
                        self._terminal_deadline = max(self._terminal_deadline,
                            time.monotonic() + remaining + (hard if phase == 0 else 0.0) + 120.0)
                if (self._terminal_rounds and not self._terminal_timed_out
                        and time.monotonic() >= self._terminal_deadline):
                    self._terminal_timed_out = True
                    s._count("trunk_terminal_drain_timeout")
                    logger.error("trunk_terminal_drain_timeout fragments=%s; discard open rounds + FINAL",
                                 sorted(self._terminal_rounds))
                if not self._terminal_rounds and self._terminal_finalize_deadline is None:
                    self._terminal_finalize_deadline = time.monotonic() + timeout_s
                try:
                    if self._terminal_timed_out and self._terminal_rounds:
                        # Expiry must release the drain even when the lease
                        # cannot be reacquired. FINAL has its own retry cap.
                        s._ingest(now)
                        self._terminal_rounds.clear()
                        if self._terminal_finalize_deadline is None:
                            self._terminal_finalize_deadline = time.monotonic() + timeout_s
                        for p in self.fragments:
                            self._terminal_seal(p, now)
                    if not s._lease_tick(now):
                        raise HomeError("terminal drain requires a live lease")
                    for p in self.fragments:
                        if p in s._inflight:
                            rec = s._retry_inflight(p, now)
                            if rec is None:
                                continue
                            self._terminal_note_record(rec)
                            if not rec.final:
                                s._last_close_at = now
                                s._gap_cursor = sorted(self.fragments).index(p) + 1
                    self._terminal_observe_closes()
                    # Retry commits can receive relay offers for the following
                    # round. Ingest them before FINAL records its contributors.
                    s._ingest(now)
                    for p in self.fragments:
                        if p not in self._terminal_rounds and p not in s._inflight:
                            self._terminal_seal(p, now)
                    if not self._terminal_timed_out:
                        initial = [p for p, (phase, _, _, _) in self._terminal_rounds.items()
                                   if phase == 0]
                        for rec in s._close_due(now, fragment_ids=initial):
                            self._terminal_note_record(rec)
                        self._terminal_observe_closes(discard_same_version=True)
                        # The phase-0 commit may have queued the successor tail,
                        # including when its deadline roster is empty.
                        s._ingest(now)
                        for p, (phase, rnd, _, _) in list(self._terminal_rounds.items()):
                            if phase != 1 or p in s._inflight or rnd is None:
                                continue
                            clock = s._clocks[p]
                            if (s._router_fragment(p)
                                    and now < clock.opened_at + clock.hard_close_s(s._live_roster(p, now))):
                                continue
                            live = s._deadline_roster(p, now)
                            hard_due = now >= clock.opened_at + clock.hard_close_s(live)
                            gap = s.close_gap_s()
                            if (not hard_due and gap > 0 and s._last_close_at is not None
                                    and now - s._last_close_at < gap):
                                continue
                            if set(live) <= clock.sent or hard_due:
                                decision = clock.poll(now, live=live)
                                if decision is None:
                                    # T2 permits all-sent closure inside grace.
                                    decision = CloseDecision('early', clock.owners, clock.cohort,
                                        clock.grace(), max(0, now-clock.opened_at), clock.period_s,
                                        live=len(live), late=len(clock.late_members(live, now)),
                                        pending=0)
                                rec = s._close_round(p, decision, now, live)
                                if rec is not None:
                                    self._terminal_note_record(rec)
                                    s._last_close_at = now
                                    s._gap_cursor = sorted(self.fragments).index(p) + 1
                        # A relay offer may arrive during the last close for
                        # the following round that FINAL is about to discard.
                        s._ingest(now)
                        self._terminal_observe_closes(discard_same_version=True)
                        for p in self.fragments:
                            if p not in self._terminal_rounds and p not in s._inflight:
                                self._terminal_seal(p, now)
                    if not self._terminal_rounds:
                        if self._terminal_finalize_deadline is None:
                            self._terminal_finalize_deadline = time.monotonic() + timeout_s
                        for p in self.fragments:
                            self._terminal_seal(p, now)
                        out = s.finalize()
                        for p in self.fragments:
                            recs = s.records(p)
                            if recs and recs[-1].final:
                                self._terminal_note_record(recs[-1])
                        return {int(p): str(d) for p, d in out.items()}
                except Exception as exc:  # retry without an ordinary tick
                    last = exc
                    if s._lease_terminal:
                        raise HomeError("terminal drain requires a live lease: lease terminal") from exc
                # Always attempt reconciliation and FINAL before reporting an
                # expired publication budget, including on outer retries.
                if (self._terminal_finalize_deadline is not None
                        and time.monotonic() >= self._terminal_finalize_deadline):
                    raise HomeError(f"finalize did not complete in {timeout_s:.0f}s after drain: {last}")
            time.sleep(min(2.0, self.cfg.tick_s))

    def _terminal_observe_closes(self, *, discard_same_version: bool = False) -> None:
        s = self.syncer
        for p, (phase, rnd, version, opened_at) in list(self._terminal_rounds.items()):
            if p in s._inflight or s._rounds[p] is rnd:
                continue
            if s._states[p].version <= version:
                if (discard_same_version and s._router_fragment(p)
                        and len(rnd.admitted) < max(1, (len(s._live_roster(p, s._now(None))) + 1) // 2)):
                    # A router sub-quorum close published nothing. Seal its
                    # replacement instead of draining another empty period.
                    del self._terminal_rounds[p]
                    continue
                # A refused retry can retarget this phase without renewing
                # its budget; it has not completed a drain round.
                self._terminal_rounds[p] = [phase, s._rounds[p], version, opened_at]
                continue
            s._count("trunk_terminal_drain_rounds")
            updates = [r.version for r in s.records(p) if r.kind == 'UPDATE']
            if updates:
                self._terminal_last_update[p] = max(updates)
            if phase == 0 and s._rounds[p] is not None and not s._states[p].stopped:
                self._terminal_rounds[p] = [1, s._rounds[p], s._states[p].version,
                                             s._clocks[p].opened_at]
            else:
                del self._terminal_rounds[p]
        if not self._terminal_rounds and self._terminal_finalize_deadline is None:
            self._terminal_finalize_deadline = time.monotonic() + self._terminal_finalize_timeout_s

    def _terminal_seal(self, p: int, now: float) -> None:
        s = self.syncer
        if s._states[p].sealed:
            return
        rnd = s._rounds[p]
        dropped = len(rnd.admitted) + len(rnd.rejected) if rnd is not None else 0
        self._terminal_last_update[p] = max(
            (r.version for r in s.records(p) if r.kind == "UPDATE"), default=self._terminal_last_update[p])
        s.metrics[f"fragment.{p}.trunk_terminal_last_update_version"] = self._terminal_last_update[p]
        logger.info("trunk_terminal_drain fragment=%s last_update_version=%s dropped_offers=%s",
                    p, self._terminal_last_update[p], dropped)
        try:
            s.finalize([p], now=now)
        finally:
            # A retryable FINAL commit already seals and detaches the round;
            # lease_lost leaves it open and must not count its offers twice.
            if dropped and s._states[p].sealed:
                s._count("trunk_terminal_dropped_offers", dropped)
                logger.error("trunk_terminal_dropped_offers fragment=%s offers=%s", p, dropped)

    def _terminal_note_record(self, rec: Any) -> None:
        if self.last_record.get(int(rec.fragment_id), {}).get("version") != int(rec.version):
            self._note_record(rec)
            self.records_seen += 1

    def shutdown(self, *, release: bool) -> None:
        lv = getattr(self, "_learner_verifier", None)
        if lv is not None:
            try:
                lv.stop_cache()
            except Exception:
                pass
            self._learner_verifier = None
        with self._lock:
            now = time.monotonic()
            if release:
                self.syncer.stop()                     # hands the lease back, forgets lease.json
            else:
                persist = getattr(self.syncer, "_persist_lease", None)
                if callable(persist):
                    persist(now)
                self.transport.close()                 # stops the renewal thread; the relay lease stays until TTL
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    def request_stop(self) -> None:
        self._stop.set()

    def request_reload(self) -> None:
        self._reload.set()

    def request_finalize(self) -> None:
        self._finalize.set()

    # -- reconfiguration / reload -----------------------------------------------

    def reconfigure(self, changes: Mapping[str, Any]) -> dict:
        fn = getattr(self.syncer, "reconfigure", None)
        if not callable(fn):
            raise HomeError("this build's TrunkSyncer has no reconfigure(); redeploy a tree with S1a's runtime reconfiguration")
        refuse_change_of_sealed_bounds(getattr(self, "_sealed_aggregate_bounds", None), changes)
        with self._lock:
            epoch = fn(**dict(changes))
        logger.info("reconfigure staged: epoch=%s changes=%s", epoch, dict(changes))
        return {"config_epoch": int(epoch), "changes": dict(changes)}

    def configure_density(self, changes: Mapping[str, Any]) -> dict:
        with self._lock:
            return {"fragments": self.syncer.configure_density(**dict(changes))}

    def reload_files(self) -> dict:
        out: dict[str, Any] = {}
        try:
            doc = gm.load_roster_doc(self.cfg.roster_file)
            roster, throughput, epoch = gm.roster_from_doc(doc)
            self.spares = gm.spare_ids_from_doc(doc)
            effective = throughput
            if self._assignment_active is not None:
                from mesh.runtime.assignment_views import roster_with_assignment

                learner_weights = [float(m.weight) for m in roster.values() if not m.owner]
                roster = roster_with_assignment(
                    roster, self._assignment_active,
                    learner_weight=min(learner_weights) if learner_weights else 0.0,
                )
                effective = self._mass_throughput(throughput, self._assignment_active)
            with self._lock:
                w_full = self.syncer.update_roster(roster, roster_epoch=epoch, throughput=effective,
                                                  live_seed_exclude=self.spares, replace=True)
            if self._assignment_active is not None:
                self._commit_mass()
            self.roster = roster
            self.throughput = throughput
            out["roster"] = {"members": len(roster), "roster_epoch": epoch, "w_full": w_full}
        except Exception as exc:  # noqa: BLE001
            out["roster_error"] = f"{type(exc).__name__}: {exc}"
            logger.exception("roster reload failed")
        path = self.cfg.reconfigure_file
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    changes = json.load(fh)
                if not isinstance(changes, Mapping):
                    raise HomeError("reconfigure file must hold a JSON object")
                changes = {k: v for k, v in changes.items() if not str(k).startswith("_")}
                out["reconfigure"] = self.reconfigure(changes) if changes else {"skipped": "empty"}
            except Exception as exc:  # noqa: BLE001
                out["reconfigure_error"] = f"{type(exc).__name__}: {exc}"
                logger.exception("reconfigure file failed")
        if os.path.isfile(self.cfg.density_file):
            try:
                with open(self.cfg.density_file, encoding="utf-8") as fh:
                    changes = json.load(fh)
                if not isinstance(changes, Mapping):
                    raise HomeError("density file must hold a JSON object")
                out["density"] = self.configure_density(changes)
            except Exception as exc:  # noqa: BLE001
                out["density_error"] = f"{type(exc).__name__}: {exc}"
                logger.exception("density file failed")
        logger.info("reload: %s", out)
        return out

    # -- status ----------------------------------------------------------------

    def _note_record(self, rec: Any) -> None:
        p = int(rec.fragment_id)
        stats = dict(rec.stats)
        self.service[p].append(float(stats.get("service_s", 0.0)))
        reason = f"{rec.kind}" + (f":{rec.reason}" if rec.reason else "")
        self.close_reasons[p][reason] += 1
        self.last_record[p] = {
            "version": int(rec.version), "kind": rec.kind, "reason": rec.reason, "final": bool(rec.final),
            "n_admitted": stats.get("n_admitted", 0.0), "n_rda": stats.get("n_rda", 0.0), "owners": stats.get("owners", 0.0),
            "late_fraction": stats.get("late_fraction", 0.0), "late_members": stats.get("late_members", 0.0),
            "live_members": stats.get("live_members", 0.0), "close_early": stats.get("close_early", 0.0),
            "grace_s": stats.get("grace_s", 0.0), "waited_s": stats.get("waited_s", 0.0),
            "service_s": stats.get("service_s", 0.0), "step_s_p50": stats.get("step_s_p50", 0.0),
            "config_epoch": stats.get("config_epoch", 0.0), "agg_rms": stats.get("agg_rms", 0.0),
            "cumulative_rms": stats.get("cumulative_rms", 0.0), "halt_consecutive": stats.get("halt_consecutive", 0.0),
            "rda.cons": stats.get("rda.cons", 0.0), "rda.N": stats.get("rda.N", 0.0),
            "rda.F_norm": stats.get("rda.F_norm", 0.0), "rda.M_norm": stats.get("rda.M_norm", 0.0),
            "rda.Dd_norm": stats.get("rda.Dd_norm", 0.0), "rda.mass": stats.get("rda.mass", 0.0),
            "rda.rho": stats.get("rda.rho", 0.0), "rda.xs": stats.get("rda.xs", 0.0),
            "rda.radial_excess": stats.get("rda.radial_excess", 0.0),
            "rda.u_norm": stats.get("rda.u_norm"),
            "rda.gate": stats.get("rda.gate"),
            "rda.cos_F_u": stats.get("rda.cos_F_u"),
            "rda.mu_eff": stats.get("rda.mu_eff"),
            "rda.applied_mass": stats.get("rda.step.mass"),
            **{f"{cls}.{key}": stats.get(f"{cls}.{key}")
               for cls in ("rda", "avg")
               for key in ("r0", "r0_track_alpha", "xs", "F_norm", "M_norm", "u_norm",
                           "mu_eff", "gate", "cap_mom", "cap_mom_eff",
                           "momentum_to_fresh", "momentum_debt_blocked")},
            "deadline_live_total": stats.get("deadline_live_total"),
            "deadline_eligible": stats.get("deadline_eligible"),
        }
        self.recent[p].append({
            "version": int(rec.version), "kind": rec.kind, "reason": rec.reason,
            "n_admitted": float(stats.get("n_admitted", 0.0)), "owners": float(stats.get("owners", 0.0)),
            "F_norm": float(stats.get("rda.F_norm", 0.0)), "M_norm": float(stats.get("rda.M_norm", 0.0)),
            "Dd_norm": float(stats.get("rda.Dd_norm", 0.0)), "avg_F_norm": float(stats.get("avg.F_norm", 0.0)),
            "agg_rms": float(stats.get("agg_rms", 0.0)), "agg_max_abs": float(stats.get("agg_max_abs", 0.0)),
            "late_fraction": float(stats.get("late_fraction", 0.0)), "service_s": float(stats.get("service_s", 0.0)),
            "config_epoch": int(float(stats.get("config_epoch", 0.0))), "zero_update": float(stats.get("zero_update", 0.0)),
        })

    @staticmethod
    def _pct(values: Sequence[float], q: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        idx = min(len(ordered) - 1, max(0, int(round(q / 100.0 * len(ordered) + 0.5)) - 1))
        return float(ordered[idx])

    def _close_phases_summary(self) -> dict[str, dict[str, float]]:
        hist = list(getattr(self.syncer, "close_phase_history", ()) or ())
        updates = [r for r in hist if r.get("kind") == "UPDATE"]
        keys = ("fetch_s", "decode_s", "fold_s", "merge_total_s", "outer_s", "publish_s", "service_s", "commit_s", "checkpoint_s", "total_close_s", "cohort_size")
        out: dict[str, dict[str, float]] = {}
        for k in keys:
            vals = [float(r.get(k, 0.0)) for r in updates]
            if vals:
                out[k] = {
                    "n": len(vals),
                    "p50": round(self._pct(vals, 50), 6),
                    "p95": round(self._pct(vals, 95), 6),
                    "max": round(max(vals), 6),
                    "mean": round(sum(vals) / len(vals), 6),
                }
        return out

    def _build_status_locked(self) -> dict:
        snap = self.syncer.snapshot()
        frags: dict[str, Any] = {}
        frag_cfg = getattr(self.syncer, "_frag_cfg", {})
        epochs = snap.get("config_epochs", {})
        for p in self.fragments:
            version, digest = self.syncer.head(p)
            service = list(self.service[p])
            cfg_p = frag_cfg.get(p) if isinstance(frag_cfg, Mapping) else None
            frags[str(p)] = {
                "version": int(version), "digest": str(digest),
                "sealed": p in snap.get("sealed", []), "stopped": p in snap.get("stopped", []),
                # sealed halt_resume_pubkey only: what a resume statement must name while the fragment is halted
                **({"halted": self.syncer.halted_info(p)} if getattr(self, "_halt_resume", None) is not None else {}),
                # sealed operator_pause only: the pause seq when the stop record is the operator's pause
                **({"paused": self.syncer.paused_info(p), "pause_seq_recorded": int((self.syncer.state(p).meta or {}).get("operator_pause_seq", 0))}
                   if getattr(self, "_operator_pause", None) is not None else {}),
                "inflight": p in snap.get("inflight", []),
                "clock": snap.get("clocks", {}).get(p, {}),
                "records": len(self.syncer.records(p)),
                "close_reasons": dict(self.close_reasons[p]),
                "last": self.last_record.get(p, {}),
                "last_close_phases": dict(getattr(self.syncer, "last_close_phases", {}).get(p, {})),
                "late_fraction": float(self.last_record.get(p, {}).get("late_fraction", 0.0)),
                "service_s": {"n": len(service), "p50": self._pct(service, 50), "p99": self._pct(service, 99),
                              "max": max(service) if service else 0.0},
                "config_epoch": int(epochs.get(p, 0)) if isinstance(epochs, Mapping) else 0,
                "memory_mode": str(getattr(cfg_p, "memory_mode", getattr(self.syncer_cfg, "memory_mode", ""))),
                "radial_target": str(getattr(cfg_p, "radial_target", "")),
                "origin": self.origin.get(p, ""),
                "finalized_digest": self.finalized.get(p, ""),
                "recent": list(self.recent[p]),
                "learning": _learning_summary(list(self.recent[p])),
                "deadline_participation": snap.get("deadline_participation", {}).get(p, {}),
                "density_policy": snap.get("density_policy", {}).get(p, {}),
            }
        lease = self.syncer.lease
        transport_m = dict(getattr(self.transport, "metrics", {}))
        expires_at = float(getattr(self.transport, "lease_expires_at", 0.0))
        _dist_pusher = getattr(self.syncer, "dist_pusher", None)
        return {
            **({"dist_mirrors": _dist_pusher.snapshot()} if _dist_pusher is not None else {}),   # sealed dist_mirrors only
            "schema": "syncer-home-status-v1",
            **({"operator_pause": {"armed_seq": (None if self.syncer._operator_pause_armed is None else int(self.syncer._operator_pause_armed.seq)),
                                   "resumed_seq": int(self.syncer._operator_pause_resumed_seq)}}
               if getattr(self, "_operator_pause", None) is not None else {}),   # sealed operator_pause only
            "host": socket.gethostname(), "pid": os.getpid(), "stamp": self.cfg.stamp,
            "code_version": self.syncer.code_version, "env_digest": self.syncer.env_digest,
            "run_id": self.cfg.run_id, "run_epoch": self.cfg.run_epoch,
            "self_relay": self.cfg.self_relay, "dial": self.cfg.dial, "relays": sorted(set(self.cfg.relays)),
            "home_fragments": list(self.fragments),
            "home_round_periods": getattr(self, "home_round_periods", {}),
            "holder": self.syncer.holder, "holder_id": self.cfg.holder_id, "term": snap.get("term"),
            "lease": {
                "held": lease is not None and not bool(snap.get("lease_lost")),
                "lost": bool(snap.get("lease_lost")), "term": None if lease is None else int(lease.term),
                "is_leader": bool(getattr(self.transport, "is_leader", False)),
                "expires_in_s": max(0.0, expires_at - time.time()) if expires_at else None,
                "renewals": transport_m.get("lease_renewals", 0.0),
                "renew_refused": transport_m.get("lease_renew_refused", 0.0),
            },
            "started": bool(snap.get("started")), "uptime_s": time.time() - self.started_at,
            "ticks": self.ticks, "records": self.records_seen,
            "tick_s": {"p50": self._pct(list(self.tick_s_window), 50), "p99": self._pct(list(self.tick_s_window), 99)},
            "close_phases_summary": self._close_phases_summary(),
            "close_phases_recent": list(getattr(self.syncer, "close_phase_history", ()) or ())[-64:],
            "config_epoch": int(snap.get("config_epoch", 0)),
            "staged": _staged_view(getattr(self.syncer, "_staged", None)),
            "memory_mode": str(getattr(self.syncer_cfg, "memory_mode", "")),
            "w_full": snap.get("w_full"), "roster_members": len(self.syncer.roster),
            "alarms": list(snap.get("alarms", [])),
            "last_error": self.last_error,
            "finalize_requested": self._finalize.is_set(), "finalized": {str(k): v for k, v in self.finalized.items()},
            "fragments": frags,
            "metrics": {k: v for k, v in dict(self.syncer.metrics).items()},
            **({"update_guards": self.update_guards.status_dict()} if getattr(self, "update_guards", None) is not None else {}),
            "transport_metrics": transport_m,
            "loop_cfg": self.loop_cfg.to_dict(),
            "bounds_id": getattr(self.bounds, "bounds_id", ""),
        }

    def _refresh_status_snapshot(self) -> dict:
        with self._lock:
            doc = self._build_status_locked()
        snap_lock = getattr(self, "_status_snap_lock", None)
        if snap_lock is not None:
            with snap_lock:
                self._status_snapshot = doc
        else:
            self._status_snapshot = doc
        return doc

    def status(self) -> dict:
        """Non-blocking status read: returns a live snapshot if ``_lock`` is
        uncontended, or the latest cached snapshot immediately if a fragment
        close is currently holding ``_lock`` (never stalls /status)."""
        if self._lock.acquire(blocking=False):
            try:
                doc = self._build_status_locked()
            finally:
                self._lock.release()
            snap_lock = getattr(self, "_status_snap_lock", None)
            if snap_lock is not None:
                with snap_lock:
                    self._status_snapshot = doc
            else:
                self._status_snapshot = doc
            return doc
        snap_lock = getattr(self, "_status_snap_lock", None)
        if snap_lock is not None:
            with snap_lock:
                cached = getattr(self, "_status_snapshot", None)
        else:
            cached = getattr(self, "_status_snapshot", None)
        if cached is not None:
            return dict(cached)
        with self._lock:
            return self._build_status_locked()

    def healthy(self) -> bool:
        if self._lock.acquire(blocking=False):
            try:
                return bool(self.syncer.lease is not None and not self.syncer.lease_lost and not self._stop.is_set())
            finally:
                self._lock.release()
        snap_lock = getattr(self, "_status_snap_lock", None)
        if snap_lock is not None:
            with snap_lock:
                cached = getattr(self, "_status_snapshot", None)
        else:
            cached = getattr(self, "_status_snapshot", None)
        if isinstance(cached, Mapping):
            lease_d = cached.get("lease") or {}
            return bool(lease_d.get("held") and not lease_d.get("lost") and not self._stop.is_set())
        return not self._stop.is_set()


def _learning_summary(recent: Sequence[Mapping[str, Any]]) -> dict:
    """UPDATE fraction, mean ||F|| and mean applied rms over the recent
    records, plus the older-half vs newer-half trend of both (ratio newer /
    older; 0 when the older half is zero). Pure arithmetic; the watcher
    decides what is an alarm."""
    n = len(recent)
    if n == 0:
        return {"n": 0, "update_fraction": 0.0, "mean_F_norm": 0.0, "mean_agg_rms": 0.0, "F_trend": 0.0, "agg_trend": 0.0,
                "last_update_version": None, "noops_since_update": 0}
    updates = [r for r in recent if r.get("kind") == "UPDATE"]
    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0  # noqa: E731
    half = max(1, n // 2)
    older, newer = list(recent)[:half], list(recent)[half:] or list(recent)[-1:]
    f_old, f_new = mean([r["F_norm"] for r in older]), mean([r["F_norm"] for r in newer])
    a_old, a_new = mean([r["agg_rms"] for r in older]), mean([r["agg_rms"] for r in newer])
    since = 0
    for r in reversed(list(recent)):
        if r.get("kind") == "UPDATE":
            break
        since += 1
    return {
        "n": n, "update_fraction": len(updates) / n,
        "mean_F_norm": mean([r["F_norm"] for r in updates]), "mean_agg_rms": mean([r["agg_rms"] for r in updates]),
        "F_trend": (f_new / f_old) if f_old > 0 else 0.0, "agg_trend": (a_new / a_old) if a_old > 0 else 0.0,
        "last_update_version": updates[-1]["version"] if updates else None, "noops_since_update": since,
    }


def _staged_view(staged: Any) -> Any:
    if staged is None:
        return None
    try:
        epoch, changes = staged
        return {"config_epoch": int(epoch), "changes": {k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in dict(changes).items()}}
    except Exception:  # noqa: BLE001
        return repr(staged)


# --------------------------------------------------------------------------
# status endpoint
# --------------------------------------------------------------------------

def make_handler(home: Home):
    class Handler(BaseHTTPRequestHandler):
        server_version = "syncer-home/1"

        def log_message(self, fmt, *args):  # noqa: D401 - quiet
            logger.debug("http %s", fmt % args)

        def _send(self, code: int, doc: Any) -> None:
            body = json.dumps(doc, sort_keys=True, default=str).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                logger.debug("http client disconnected while writing %s response", code)

        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/status":
                self._send(200, home.status())
            elif path == "/healthz":
                ok = home.healthy()
                self._send(200 if ok else 503, {"ok": ok})
            else:
                self._send(404, {"error": "not found", "paths": ["/status", "/healthz"]})

        def _authorized(self, body: Mapping) -> bool:
            peer = self.client_address[0]
            if peer not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
                return False
            token = self.headers.get("X-Mesh-Control-Token", "") or str(body.get("token", ""))
            return bool(token) and secrets.compare_digest(token, home.control_token)

        def do_POST(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except ValueError:
                self._send(400, {"error": "body is not JSON"})
                return
            if not isinstance(body, Mapping):
                self._send(400, {"error": "body must be a JSON object"})
                return
            if not self._authorized(body):
                self._send(403, {"error": "control requires a loopback peer and the control token"})
                return
            try:
                if path == "/reconfigure":
                    changes = {k: v for k, v in body.items() if k != "token"}
                    self._send(200, home.reconfigure(changes))
                elif path == "/density":
                    self._send(200, home.configure_density({k: v for k, v in body.items() if k != "token"}))
                elif path == "/reload":
                    self._send(200, home.reload_files())
                elif path == "/finalize":
                    home.request_finalize()
                    self._send(202, {"finalize": "requested"})
                elif path == "/operator_pause" and getattr(home, "_operator_pause", None) is not None:
                    # sealed operator_pause: the operator's signed pause or resume statement for the run
                    self._send(200, home.submit_operator_pause({k: v for k, v in body.items() if k != "token"}))
                elif path == "/resume" and getattr(home, "_halt_resume", None) is not None:
                    # sealed halt_resume_pubkey: the operator's signed statement for one halted fragment
                    self._send(200, home.submit_halt_resume({k: v for k, v in body.items() if k != "token"}))
                elif path == "/handoff":
                    frags = body.get("fragments")
                    if not isinstance(frags, list):
                        self._send(400, {"error": "handoff requires 'fragments' list"})
                        return
                    timeout_s = float(body.get("timeout_s", 15.0))
                    self._send(200, home.handoff_fragments([int(x) for x in frags], timeout_s=timeout_s))
                elif path == "/rebalance":
                    from mesh.runtime.trunk_home_map import compute_home_map
                    if "home_map" in body and isinstance(body["home_map"], Mapping):
                        new_map = {int(k): str(v) for k, v in body["home_map"].items()}
                    elif "active_homes" in body and isinstance(body["active_homes"], list) and body["active_homes"]:
                        new_map = compute_home_map(
                            body["active_homes"],
                            n_fragments=int(home.cfg.fragments),
                            n_homes=body.get("n_homes"),
                        )
                    else:
                        self._send(400, {"error": "rebalance requires 'home_map' or non-empty 'active_homes'"})
                        return
                    self._send(200, home.apply_home_map(new_map, epoch=body.get("epoch")))
                else:
                    self._send(404, {"error": "not found", "paths": ["/reconfigure", "/density", "/reload", "/finalize", "/handoff", "/rebalance"]})
            except Exception as exc:  # noqa: BLE001 - report, never crash the server
                self._send(400, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def serve_status(home: Home, bind: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((bind, port), make_handler(home))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, name="syncer-home-status", daemon=True)
    thread.start()
    home.server = server
    return server


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-file", help="KEY=VALUE file; fills variables the environment does not set")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="start, ONE tick, print /status, release the lease, exit")
    mode.add_argument("--ticks", type=int, default=None, help="run N ticks then exit (lease persisted)")
    mode.add_argument("--finalize", action="store_true", help="boot (resuming), seal every home fragment, print digests, exit")
    ap.add_argument("--resume", choices=("auto", "never", "require"), default="auto",
                    help="auto: checkpoint on the relay wins, else genesis; never: genesis only (refused if the head moved); "
                         "require: a checkpoint is mandatory")
    ap.add_argument("--status-port", type=int, default=None, help="override MESH_TRUNK_STATUS_PORT")
    ap.add_argument("--status-bind", default=None, help="override MESH_TRUNK_STATUS_BIND")
    ap.add_argument("--no-status", action="store_true", help="do not serve the status endpoint")
    ap.add_argument("--release-on-exit", action="store_true",
                    help="hand the lease back on exit (decommission); default persists it for a same-holder restart")
    ap.add_argument("--finalize-timeout", type=float, default=600.0)
    ap.add_argument("--print-config", action="store_true", help="print the resolved configuration and exit")
    ap.add_argument("--capture-offers-dir", default="", help="guards lane: record offers that pass intake and each commit's dispositions under this directory for offline analysis (default: off)")
    ap.add_argument("--reference-spool", default="", help="update guards: directory shared with the trusted reference worker (requests and results for duplicate-window recomputation and the held-out loss probe); default: none, nothing is asked")
    ap.add_argument("--capture-offers-max-mb", type=int, default=2048, help="guards lane: stop capturing at this many MiB (default 2048)")
    ap.add_argument("--production", action="store_true", help="Enforce full production launch policy on the verified RunObject")
    ap.add_argument("--allow-legacy-unmarked-run-object", action="store_true",
                    help="Operator-only switch to start from an older unmarked RunObject carrying proof-only keys (logged loudly on every start; refused with --production)")
    ap.add_argument("--log-level", default=os.environ.get("MESH_TRUNK_SYNCER_LOG_LEVEL", "INFO"))
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.production and args.allow_legacy_unmarked_run_object:
        print(
            "REFUSED_CONFLICTING_FLAGS: trunk-home: --allow-legacy-unmarked-run-object cannot be combined with --production",
            file=sys.stderr,
        )
        return 2
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.env_file:
        load_env_file(args.env_file)
    from mesh.runtime.trunk_syncer.successor import validate as validate_successor
    try:
        contract = validate_successor('home')
    except ValueError as exc:
        print(f'config error: {exc}', file=sys.stderr)
        return 2
    if contract:
        logger.info('successor_contract=%s', json.dumps(contract, sort_keys=True))
    try:
        cfg = HomeConfig(
            require_production=bool(args.production),
            allow_legacy_unmarked=bool(args.allow_legacy_unmarked_run_object),
        )
    except HomeError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.status_port is not None:
        cfg.status_port = int(args.status_port)
    if args.status_bind:
        cfg.status_bind = str(args.status_bind)
    if args.print_config:
        doc = cfg.to_dict()
        doc["home_fragments"] = cfg.home_fragments()
        print(json.dumps(doc, indent=1, sort_keys=True))
        return 0
    try:
        home = Home(cfg, resume=args.resume)
    except (HomeError, gm.GenesisManifestError) as exc:
        print(f"boot refused: {exc}", file=sys.stderr)
        return 3
    if args.capture_offers_dir:  # guards lane hook: bounded offline capture, default off
        from mesh.guards.offer_capture import OfferCapture
        home.syncer.offer_capture = OfferCapture(args.capture_offers_dir, max_bytes=int(args.capture_offers_max_mb) * 1024 * 1024, views=home.views)
    if args.reference_spool and home.update_guards is not None:  # update guards hook: trusted reference machine
        from mesh.guards.reference_queue import ReferenceSpool
        home.update_guards.attach_reference_queue(ReferenceSpool(args.reference_spool))
        from mesh.guards.spot_home import attach_spot_validation; attach_spot_validation(home, args.reference_spool, capture_dir=args.capture_offers_dir, class_directory=getattr(home.update_guards, "attestation", None))  # sealed spot validation only: nothing without the key
    release = bool(args.release_on_exit or args.dry_run)

    def _on_term(signum, _frame):
        logger.warning("signal %s: finishing the current tick, then exiting", signum)
        home.request_stop()

    def _on_hup(_signum, _frame):
        home.request_reload()

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _on_hup)
    if not args.no_status:
        try:
            serve_status(home, cfg.status_bind, cfg.status_port)
        except OSError as exc:
            print(f"status endpoint {cfg.status_bind}:{cfg.status_port} unavailable: {exc}", file=sys.stderr)
            return 4
    rc = 0
    try:
        term = home.start()
        if term is None:
            logger.warning("lease held by a predecessor; ticking until it lapses (status: lease.lost)")
        if args.finalize:
            digests = home.finalize(timeout_s=args.finalize_timeout)
            print(json.dumps({"finalized": {str(p): d for p, d in sorted(digests.items())}, "run_id": cfg.run_id,
                              "home": cfg.self_relay}, sort_keys=True))
        elif args.dry_run:
            home.tick()
            print(json.dumps(home.status(), sort_keys=True, default=str))
        else:
            rc = home.run(max_ticks=args.ticks)
    except (HomeError, gm.GenesisManifestError) as exc:
        print(f"home failed: {exc}", file=sys.stderr)
        rc = 5
    except Exception:  # noqa: BLE001
        logger.exception("home crashed")
        rc = 6
    finally:
        try:
            home.shutdown(release=release)
        except Exception:  # noqa: BLE001
            logger.exception("shutdown failed")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
