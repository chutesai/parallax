#!/usr/bin/env python3
"""Push ONE runtime-controls document to every host (trainers and home
syncers) -- ``mesh/runtime/runtime_controls.py`` is the file contract.

    uv run python ops/fleet/push_runtime_controls.py --mapping MAPPING.json \\
        [--nodes n3,n7,box-n] [--controls-path TEMPLATE] [--log-path TEMPLATE] [--dry-run]
        [--relays SERVICES.json] [--syncer-state-dir TEMPLATE] [--density-ack-timeout 60] \\
        # `set --density` / `clear --density` also deliver the document to the four relay home syncers
        # and wait for each home's density.json acknowledgement; the per-home fragment set (the
        # 24-fragment coverage check) comes from <release>/relay/home.<name>.env, i.e. --mapping /
        # --wrappers must point into the release tree (or pass --relays + --syncer-state-dir).
        set  [--sequence auto|N] [--note TEXT] [--ttl-s S] [--expires-step N] [--replace] [--current PATH]
             [--momentum-mu F] [--momentum-floor F] [--momentum-force] [--momentum-reset] [--momentum-cap-mult X]
             [--momentum-avg-mu F] [--momentum-avg-floor F] [--momentum-avg-force] [--momentum-avg-reset]
             [--momentum-avg-cap-mult X]
                                   (outer_momentum / outer_momentum_avg are HOME-syncer entries: a push that sets or
                                    clears one is delivered to the four homes too (same mapping requirements as
                                    --density); --momentum-cap-mult X multiplies the coupled momentum cap ratio,
                                    0 < X <= 8, applied at the next version. A home that held a HIGHER sequence
                                    from a since-deleted file ignores a lower one: the homes expose no applied
                                    sequence here, so confirm with the syncer's runtime_controls_override log line)
             [--checkpoint-step auto|N] [--checkpoint-margin 1536]
             [--hold-ahead-steps N] [--accum-multiplier F] [--accum-freeze N] [--pause]
             [--profile-steps N] [--log-every N] [--extra-keys k1,k2] [--entries-json FILE]
             [--force-keyframe SEL,SEL] [--resync SEL,SEL]   (SEL = all | owner:N | moeL.expertE)
             [--lr-multiplier F | --lr-multiplier-relative F] [--lr-expert-multiplier F]
             [--lr-shape cosine|linear --lr-horizon-tokens H [--lr-min-ratio R]]
             [--lr-expires-step N | --lr-ttl-s S] [--lr-anneal-end-tokens T --tokens-per-step N]
                                   (live LR x F on every box -- absolute, or RELATIVE to the live multiplier: 0.7 on a
                                    live 0.7 = 0.49 written; expert lane x F on top; shape/horizon = replace the sealed
                                    decay from now with a cosine/linear ramp to R x peak at H tokens; an lr push is a
                                    FIELD-LEVEL edit of the live lr entry: unnamed fields and the expiry are inherited;
                                    the anneal-end check warns when the entry would lapse before T)
             [--clip FAMILY.FIELD=VALUE ...] [--clip-clear-family FAMILY ...]
                                   (live per-family gradient clip: a FIELD-LEVEL edit of the live clip entry.
                                    gdn2_tiny fields are mode, mult (value is an alias), relax_steps, relax_mult,
                                    reset_on; every other family is mode, value. Unnamed fields, families not named,
                                    and the expiry are inherited unless --expires-step/--ttl-s is set.
                                    --clip-clear-family drops that family so its seal applies again; dropping the
                                    last family removes the clip entry, same as clear --entry clip)
             [--density F [--density-avg X]]   (trunk sync density: a NEW committed capture policy on the home syncers,
                                    applied at the next trunk boundary, never to in-flight offers; trainers latch it
                                    for the same boundary; ``clear --entry density`` restores the sealed schedule)
        clear (--entry NAME ... | --all) [--sequence auto|N] [--note TEXT] [--current PATH]
        show

    --dyn --endpoints URL[,URL...] --run-id HEX --run-genesis-id HEX --lineage-id HEX
        --supervisor-peer HEX --root-pubkey FILE --cluster-genesis FILE
        --control-service-cert FILE
        write the same document through T-44, and `order` through T-45, on the control
        store. No SSH. The three files are the 32-byte image root verify key, the
        root-signed ClusterGenesis envelope, and the root-signed ControlServiceCert
        envelope that genesis names. This process verifies that chain before it
        acquires the supervisor election for the write and releases it after.
        A verified initial voter of this run is the bootstrap exception. Any other
        peer is refused unless the caller supplies a certified candidate guard.
        It refuses when another supervisor is already live.
        After a committed T-44 or T-45, the same lease runs the non-release
        policy refresh so the new orders_cid and controls_cid reach trainers.
        The request journal keeps publication pending until that refresh
        succeeds. A resubmit resolves the original receipt first and, when
        PolicyCopy is stale, acquires the supervisor and retries only the
        refresh. A receipt whose policy is already current does not elect.
        Authority or refresh unavailability leaves publication pending.
        The prepared request (q, payload, sequence) is written to --request-file
        (default .mesh-dyn-<run-id>.request.json) before submit. A rerun while that
        request is unresolved resubmits the identical q and does not allocate a new
        sequence. `resubmit FILE` and `receipt` query or send that request.
        Omit --dyn and the static --mapping / --wrappers path is unchanged.
        order --participant-id PID --incarnation N --participant-term N
             --action drain|stop|rejoin --reason TEXT --expiry-unix-ms MS

MERGE SEMANTICS (2026-09-16).  ``set`` READS the fleet's current document
(the highest-sequence valid file among the selected hosts, or ``--current
PATH``), keeps every still-active entry it does not name (a ``ttl_s`` is
re-based to the seconds left until its original deadline; an entry past
its ``expires_step`` -- judged at the fleet's max step when ``--log-path``
is given -- or past its ttl is dropped), replaces the named entries, bumps
the sequence and writes the MERGED document; the printed document is the
full resulting document.  A density-only push therefore never clears a
live ``lr`` cut and an lr-only push never snaps the density back.
``--replace`` restores the old replace-the-whole-document semantics
explicitly.  ``clear --entry NAME`` (repeatable) removes only those
entries; ``clear --all`` is required to turn everything off.

Targets come from a mapping JSON (a list of ``{node_id, alias, target,
port, ssh_identity, role}`` rows, e.g. reports/.../production_start012/
mapping.json) or from a generator ``WRAPPERS.json`` (``wrappers`` map:
``ssh_target``, ``ssh_identity``, ``node_id``, ``name``, ``env``).
``--nodes`` selects a subset by ``n<id>``, ``<id>`` or alias (pause only
the three fastest boxes); default = every row.

Remote paths are TEMPLATES with ``{node_id}`` / ``{alias}`` placeholders:
``--controls-path`` (default: the row's ``env.MESH_RUNTIME_CONTROLS_FILE``,
else the directory of ``env.MESH_SAVE_SCHEDULE_FILE`` + runtime_controls.json;
required otherwise) and ``--log-path`` (the trainer's stdout log; needed by
``show``, ``--sequence auto`` and ``--checkpoint-step auto``).

Writes are ATOMIC on the host (mktemp in the target directory + mv -f)
and verified by reading the file back.  ``--sequence auto`` reads every
host's current file and last ``runtime_controls_applied`` line and uses
max + 1 (a document must be strictly newer than what any host holds).
``--checkpoint-step auto`` = fleet max step + margin (default 1536)
rounded UP to 512, never below max + 1024 -- every box must accept the
request before the earliest presave fence.  ``--dry-run`` prints the
document and every remote command and writes nothing (with an explicit
``--sequence`` it opens no connection at all).

SSH: plain ``ssh -n -o BatchMode=yes -o ConnectTimeout=15``, explicit
``-p`` / ``-i``, absolute remote paths only (never ``~``).  No secrets.
Exit 0 = every selected host written and verified; 2 = partial (a host
unreachable or its verify mismatched; the others were written); 1 = usage
or planning error (nothing written).
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dataclasses import replace as dc_replace  # noqa: E402

from mesh.runtime.family_clip_spec import CLIP_FAMILIES  # noqa: E402
from mesh.runtime.runtime_controls import (  # noqa: E402
    ENTRY_CHECKPOINT,
    ENTRY_CLIP,
    ENTRY_DENSITY,
    ENTRY_TERNARY_HYSTERESIS,
    ENTRY_ADAPTER_RESEED,
    ENTRY_ADAPTER_GRAD_CORRECTION,
    ADAPTER_RESEED_MODES,
    ADAPTER_GRAD_CORRECTION_MODES,
    ENTRY_OWNER_STEP_EVERY,
    OWNER_STEP_EVERY_MAX,
    ENTRY_EXPERT_REPAIR,
    ENTRY_GOVERNOR,
    ENTRY_LOG,
    ENTRY_PROFILE,
    ENTRY_LR,
    ENTRY_WD,
    ENTRY_OUTER_MOMENTUM,
    ENTRY_OUTER_MOMENTUM_AVG,
    ENTRY_TYPES,
    ControlsDocument,
    ControlsError,
    entry_to_dict,
    parse_controls_document,
    parse_controls_text,
    pack_pulled_document,
    parse_entry,
    parse_issued_at,
    render_controls,
)
from mesh.runtime.save_schedule import STEP_ALIGN  # noqa: E402

DEFAULT_CHECKPOINT_MARGIN = 1536
MIN_CHECKPOINT_LEAD = 1024
LOG_TAIL_BYTES = 4 * 1024 * 1024
SSH_OPTS = (
    "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=10",
    "-o", "ServerAliveCountMax=3", "-o", "StrictHostKeyChecking=accept-new",
)
_STEP_LINE = re.compile(r"(?:^|\s)step=(\d+) C=\d+(?:\s|$)")
_APPLIED_LINE = re.compile(r"runtime_controls_applied=(\{.*\})\s*$")


class PushError(RuntimeError):
    """Usage / planning error: nothing was written."""


@dataclass(frozen=True)
class Target:
    node_id: int
    alias: str
    target: str  # user@host
    port: int
    ssh_identity: str
    role: str = ""
    env: Mapping[str, str] | None = None

    def fmt(self, template: str) -> str:
        return template.format(node_id=self.node_id, alias=self.alias)


# --------------------------------------------------------------------------
# targets
# --------------------------------------------------------------------------


def load_targets(path: str | os.PathLike) -> list[Target]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows: list[Target] = []
    if isinstance(data, list):
        for row in data:
            if not isinstance(row, Mapping) or "node_id" not in row or "target" not in row:
                raise PushError(f"mapping row without node_id/target: {row!r}")
            rows.append(Target(
                node_id=int(row["node_id"]), alias=str(row.get("alias") or f"n{int(row['node_id'])}"),
                target=str(row["target"]), port=int(row.get("port") or 22),
                ssh_identity=str(row.get("ssh_identity") or ""), role=str(row.get("role") or ""),
                env=dict(row.get("env") or {}) if isinstance(row.get("env"), Mapping) else None,
            ))
    elif isinstance(data, Mapping) and isinstance(data.get("wrappers"), Mapping):
        for name, row in data["wrappers"].items():
            if not isinstance(row, Mapping) or "node_id" not in row or "ssh_target" not in row:
                raise PushError(f"WRAPPERS entry {name!r} without node_id/ssh_target")
            target = str(row["ssh_target"])
            port = 22
            if ":" in target.rsplit("@", 1)[-1]:
                host, _, p = target.rpartition(":")
                target, port = host, int(p)
            rows.append(Target(
                node_id=int(row["node_id"]), alias=str(row.get("name") or name), target=target,
                port=int(row.get("ssh_port") or port), ssh_identity=str(row.get("ssh_identity") or ""),
                role=str(row.get("role") or ""),
                env=dict(row.get("env") or {}) if isinstance(row.get("env"), Mapping) else None,
            ))
    else:
        raise PushError("targets file is neither a mapping list nor a WRAPPERS.json document")
    rows.sort(key=lambda t: t.node_id)
    seen = set()
    for t in rows:
        if t.node_id in seen:
            raise PushError(f"duplicate node_id {t.node_id} in targets")
        seen.add(t.node_id)
    return rows


def home_env(source, name, service):
    env = dict(service.get("env") or {})
    home_file = Path(source).parent / "relay" / f"home.{name}.env"
    if home_file.exists():
        env.update(dict(line.split("=", 1) for line in home_file.read_text().splitlines()
                        if "=" in line and not line.startswith("#")))
    return env


def home_lambda_sealed(source, *, relays=None):
    """Read home seals locally, before opening any transport connection."""
    root = Path(source).parent
    data = json.loads(Path(source).read_text())
    services = data.get("services") if isinstance(data, dict) else None
    service_file = Path(relays) if relays else root / "START_LINE_SERVICES.json"
    if relays or services is None:
        services = json.loads(service_file.read_text()) if service_file.exists() else {}
    return any(str(home_env(source, name, (services or {}).get(name, {})).get("MESH_LAMBDA_SEAL", "")).strip() == "1"
               for name in ('relay_a', 'relay_b', 'relay_c', 'relay_d'))


def load_syncer_targets(source, *, relays=None, state_dir=None):
    """All homes, independently of --nodes. Services pin SSH and state paths."""
    root = Path(source).parent
    data = json.loads(Path(source).read_text())
    service_file = Path(relays) if relays else root / "START_LINE_SERVICES.json"
    services = data.get("services") if isinstance(data, dict) else None
    if relays or services is None:
        if not service_file.exists():
            raise PushError("density requires every home: provide --relays SERVICES.json and --syncer-state-dir TEMPLATE")
        services = json.loads(service_file.read_text())
    if not isinstance(services, dict) or set(services) != {"relay_a", "relay_b", "relay_c", "relay_d"}:
        raise PushError("density relay services must name relay_a, relay_b, relay_c and relay_d exactly once")
    targets = []
    for index, (name, service) in enumerate(sorted(services.items())):
        env = home_env(source, name, service)
        directory = state_dir or service.get("syncer_state_dir") or env.get("MESH_TRUNK_SYNCER_STATE_DIR")
        if not directory:
            raise PushError(f"density home {name}: syncer state directory unknown")
        target = str(service.get("ssh_target") or service.get("target") or "")
        if not target:
            raise PushError(f"density home {name}: SSH target unknown")
        port = int(service.get("ssh_port") or service.get("port") or 22)
        if ":" in target.rsplit("@", 1)[-1]:
            target, raw_port = target.rsplit(":", 1)
            port = int(raw_port)
        env['MESH_RUNTIME_CONTROLS_FILE'] = str(directory).format(alias=name, node_id=-index-1).rstrip('/') + '/runtime_controls.json'
        t = Target(-index-1, name, target, port, str(service.get("ssh_identity") or ""), 'home_syncer', env)
        controls_path_for(t, None)
        targets.append(t)
    return targets


def density_acknowledged(payload, doc, target):
    """Require the new document AND matching pending (or already committed) policies."""
    try:
        entry = doc.active_entries(step=None, now=time.time()).get(ENTRY_DENSITY)
        ack = payload['runtime_controls']
        if int(ack['sequence']) != doc.sequence:
            return False
        if ack['source'] != ('override' if entry is not None else 'sealed'):
            return False
        if entry is not None and (ack['rda'] != entry.rda or ack['avg'] != entry.avg):
            return False
        env = target.env or {}
        if 'MESH_TRUNK_RUN_EPOCH' in env and int(payload['run_epoch']) != int(env['MESH_TRUNK_RUN_EPOCH']):
            return False
        fragments = payload['fragments']
        if not fragments:
            return False
        if env.get('MESH_TRUNK_RELAYS') and env.get('MESH_TRUNK_SELF_RELAY'):
            from mesh.runtime.trunk_home_map import resolve_home_map
            homes = resolve_home_map(env=env)
            expected = {str(f) for f, relay in homes.items() if relay == env['MESH_TRUNK_SELF_RELAY']}
            if set(fragments) != expected:
                return False
        for control in fragments.values():
            policy = control.get('pending') or control['active']
            if policy['rda'] != ack['rda'] or (ack['avg'] is not None and policy['avg'] != ack['avg']):
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def select_targets(rows: Sequence[Target], nodes: str | None) -> list[Target]:
    if not nodes:
        return list(rows)
    wanted = [tok.strip() for tok in nodes.split(",") if tok.strip()]
    out: list[Target] = []
    for tok in wanted:
        key = tok[1:] if tok.lower().startswith("n") and tok[1:].isdigit() else tok
        match = [t for t in rows if (key.isdigit() and t.node_id == int(key)) or t.alias == tok]
        if not match:
            raise PushError(f"--nodes: {tok!r} matches no target")
        out.extend(m for m in match if m not in out)
    return out


def controls_path_for(t: Target, template: str | None) -> str:
    if template:
        path = t.fmt(template)
    else:
        env = t.env or {}
        path = str(env.get("MESH_RUNTIME_CONTROLS_FILE") or "").strip()
        if not path:
            sched = str(env.get("MESH_SAVE_SCHEDULE_FILE") or "").strip()
            if sched:
                path = os.path.join(os.path.dirname(sched), "runtime_controls.json")
    if not path:
        raise PushError(f"n{t.node_id} {t.alias}: controls path unknown; pass --controls-path TEMPLATE")
    if not path.startswith("/") or "~" in path:
        raise PushError(f"n{t.node_id} {t.alias}: controls path must be absolute without '~': {path}")
    return path


def log_path_for(t: Target, template: str | None) -> str | None:
    if not template:
        return None
    path = t.fmt(template)
    if not path.startswith("/") or "~" in path:
        raise PushError(f"n{t.node_id} {t.alias}: log path must be absolute without '~': {path}")
    return path


# --------------------------------------------------------------------------
# remote commands (POSIX sh; absolute paths; single-quoted literals)
# --------------------------------------------------------------------------


def _q(value: str) -> str:
    return shlex.quote(value)


def read_cmd(path: str) -> str:
    return (f"f={_q(path)}; if [ -f \"$f\" ]; then printf 'FILE '; base64 \"$f\" | tr -d '\\n'; "
            "else printf 'NOFILE'; fi; printf '\\n'")


def write_cmd(path: str, text: str) -> str:
    """Atomic write: mktemp in the target directory, decode, chmod, mv -f,
    then echo the file back for verification."""
    b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
    d = os.path.dirname(path)
    return (
        f"d={_q(d)}; f={_q(path)}; mkdir -p \"$d\" && t=$(mktemp \"$d/.runtime_controls.XXXXXX\") && "
        f"printf '%s' {_q(b64)} | base64 -d > \"$t\" && chmod 644 \"$t\" && mv -f \"$t\" \"$f\" && "
        "printf 'VERIFY '; base64 \"$f\" | tr -d '\\n'; printf '\\n'"
    )


def show_cmd(path: str, log: str | None) -> str:
    parts = [read_cmd(path)]
    if log:
        parts.append(f"printf 'FOLDCLOCK '; tail -c {LOG_TAIL_BYTES} {_q(log)} 2>/dev/null "
                     "| grep -F 'fold_cadence_clock ' | tail -n 1; printf '\\n'")
        parts.append(f"printf 'FOLDACK '; tail -c {LOG_TAIL_BYTES} {_q(log)} 2>/dev/null "
                     "| grep -F 'runtime_controls_fold_cadence_staged=' | tail -n 1; printf '\\n'")
        parts.append(
            f"printf 'APPLIED '; tail -c {LOG_TAIL_BYTES} {_q(log)} 2>/dev/null | grep -F 'runtime_controls_applied=' "
            f"| tail -n 1; printf '\\nSTEP '; tail -c {LOG_TAIL_BYTES} {_q(log)} 2>/dev/null | grep -E 'step=[0-9]+ C=' "
            f"| tail -n 1; printf '\\nREPAIR '; tail -c {LOG_TAIL_BYTES} {_q(log)} 2>/dev/null "
            "| grep -F 'runtime_controls_expert_repair' | tail -n 1; printf '\\n'"
        )
    return "; ".join(parts)


def parse_remote_output(text: str) -> dict:
    """``{"file": ControlsDocument|None, "file_error": str, "applied": dict|None,
    "step": int|None, "verify": bytes|None}`` from a command's stdout."""
    out: dict = {"file": None, "file_error": "", "applied": None, "step": None, "verify": None, "raw": text,
                 "repair": None, "fold_ack": None}
    for line in text.splitlines():
        if line.startswith("FOLDCLOCK "):
            match = re.search(r"fleet_tokens=(\d+) available=1", line)
            out["fleet_tokens"] = int(match.group(1)) if match else None
        if line.startswith("FOLDACK ") and "runtime_controls_fold_cadence_staged=" in line:
            try:
                out["fold_ack"] = json.loads(line.split("runtime_controls_fold_cadence_staged=", 1)[1])
            except ValueError:
                pass
        elif line.startswith("FILE "):
            try:
                raw = base64.b64decode(line[5:].strip() or b"")
                out["file"] = parse_controls_text(raw)
            except (ValueError, ControlsError) as exc:
                out["file_error"] = f"{type(exc).__name__}: {exc}"
        elif line.startswith("VERIFY "):
            try:
                out["verify"] = base64.b64decode(line[7:].strip() or b"")
            except ValueError:
                out["verify"] = None
        elif line.startswith("APPLIED "):
            m = _APPLIED_LINE.search(line)
            if m:
                try:
                    out["applied"] = json.loads(m.group(1))
                except ValueError:
                    out["applied"] = None
        elif line.startswith("STEP "):
            m = _STEP_LINE.search(line[5:])
            if m:
                out["step"] = int(m.group(1))
        elif line.startswith("REPAIR "):
            out["repair"] = line[7:].strip() or None
    return out


# --------------------------------------------------------------------------
# transports
# --------------------------------------------------------------------------


class SshTransport:
    def __init__(self, timeout_s: float = 60.0) -> None:
        self.timeout_s = float(timeout_s)

    def run(self, t: Target, cmd: str) -> tuple[int, str, str]:
        argv = ["ssh", *SSH_OPTS, "-p", str(int(t.port))]
        if t.ssh_identity:
            argv += ["-i", t.ssh_identity]
        argv += [t.target, cmd]
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=self.timeout_s, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return 255, "", f"{type(exc).__name__}: {exc}"
        return int(proc.returncode), proc.stdout, proc.stderr


# --------------------------------------------------------------------------
# planning (pure)
# --------------------------------------------------------------------------


def round_up(value: int, align: int = STEP_ALIGN) -> int:
    value = int(value)
    return -(-value // int(align)) * int(align)


def plan_checkpoint_step(max_step: int, *, margin: int = DEFAULT_CHECKPOINT_MARGIN, min_lead: int = MIN_CHECKPOINT_LEAD) -> int:
    """``max_step + margin`` rounded UP to 512, never below ``max_step +
    min_lead`` (rounded up): the set_save_cadence rule."""
    if int(margin) < 1 or int(min_lead) < 1:
        raise PushError("checkpoint margin and min lead must be >= 1")
    s = round_up(int(max_step) + int(margin))
    floor = round_up(int(max_step) + int(min_lead))
    return max(s, floor)


def _entry(**kw) -> dict:
    return {k: v for k, v in kw.items() if v is not None}


def _momentum_requested(args, cls: str) -> bool:
    """``cls`` "" (rda) or "avg_": any outer-momentum field given for that entry."""
    values = [getattr(args, f"momentum_{cls}{name}", None) for name in ("mu", "floor", "cap_mult")]
    return (any(v is not None and v is not False for v in values)
            or bool(getattr(args, f"momentum_{cls}force", False)) or bool(getattr(args, f"momentum_{cls}reset", False)))


def _momentum_entry(args, cls: str, common: Mapping) -> dict:
    return {"mu": getattr(args, f"momentum_{cls}mu", None), "floor": getattr(args, f"momentum_{cls}floor", None),
            "force_apply": bool(getattr(args, f"momentum_{cls}force", False)),
            "reset": bool(getattr(args, f"momentum_{cls}reset", False)),
            "cap_mult": getattr(args, f"momentum_{cls}cap_mult", None), **common}


# Entries the HOME syncers act on: a push that sets or clears one of them is delivered to the homes.
HOME_ENTRIES = (ENTRY_DENSITY, ENTRY_OUTER_MOMENTUM, ENTRY_OUTER_MOMENTUM_AVG)


def refuse_home_flatten(home_results: Mapping, doc_entries: Mapping, touched: Sequence[str], allowed,
                        *, new_issued_epoch: float | None = None) -> None:
    """The merged document is built from the TRAINERS' base; a home can hold a home entry the trainers never saw
    (an outer_momentum override written to the homes only) or lack one the trainers carry. Refuse to change, drop
    OR newly activate any home entry this push does not name, unless ``--allow-divergent NAME``."""
    problems = []
    for label, row in home_results.items():
        if row.get("error"):
            continue
        home_entries = _home_active_entries(row)
        for name in HOME_ENTRIES:
            if name in touched or name in (allowed or []):
                continue
            have = home_entries.get(name)
            want = doc_entries.get(name)
            if have is None and want is None:
                continue
            if not _same_entry_value(name, want, have, new_issued_epoch=new_issued_epoch,
                                     home_issued_epoch=_home_issued_epoch(row)):
                verb = "dropped" if want is None else ("activated" if have is None else "changed")
                problems.append(f"{label}:{name} {verb} ({have!r} -> {want!r})")
    if problems:
        raise PushError("the homes hold home-syncer entries this push would change or drop without naming them ("
                        + "; ".join(problems) + "). Name the entry in this push (e.g. set --momentum-..., "
                        "clear --entry NAME), or pass --allow-divergent NAME to overwrite deliberately")


def _home_active_entries(row: Mapping) -> dict:
    """A home's ACTIVE entries (an expired override is inert there: carrying a same-valued active one would
    reactivate it)."""
    doc = row.get("file")
    if doc is None:
        return {}
    return doc.active_entries(step=None, now=time.time())


def _home_issued_epoch(row: Mapping) -> float | None:
    doc = row.get("file")
    return None if doc is None else doc.issued_at_epoch


# a carried ttl_s is re-based to the seconds left at push time: deadlines that agree within this slack are the same
DEADLINE_SLACK_S = 30.0


def _same_entry_value(name: str, raw: Mapping | None, parsed: Any, *, new_issued_epoch: float | None = None,
                      home_issued_epoch: float | None = None) -> bool:
    """Same VALUES and the same effective lifetime: the same expires_step and, for a ttl, the same wall-clock
    deadline (issued_at + ttl_s; a carried ttl_s is re-based, so deadlines are compared within DEADLINE_SLACK_S).
    Without both issue times only the values and the presence of a ttl are compared."""
    if raw is None or parsed is None:
        return raw is None and parsed is None
    try:
        want = parse_entry(name, raw)
    except (ControlsError, TypeError):
        return False
    try:
        if dc_replace(want, expires_step=None, ttl_s=None) != dc_replace(parsed, expires_step=None, ttl_s=None):
            return False
    except TypeError:
        return False
    if want.expires_step != parsed.expires_step or (want.ttl_s is None) != (parsed.ttl_s is None):
        return False
    if want.ttl_s is not None and new_issued_epoch is not None and home_issued_epoch is not None:
        return abs((new_issued_epoch + want.ttl_s) - (home_issued_epoch + parsed.ttl_s)) <= DEADLINE_SLACK_S
    return True


def invocation_names(args) -> list[str]:
    """The entry names a ``set`` invocation writes (before any merge)."""
    names: list[str] = []
    if getattr(args, "norm_clip_multiplier", None) is not None:
        names.append("norm_clip")
    if any(getattr(args, name, None) is not None for name in ("restart_every_tokens", "rewarm_min_updates")):
        names.append("head_policy")
    if getattr(args, "fleet_correction_scale", None) is not None:
        names.append("fleet_correction_scale")
    if any(getattr(args, name, None) is not None for name in ("owner_coefficient", "fleet_optimizer", "muon_balance")):
        names.append("fold_balance")
    if getattr(args, "fold_ref_rows", None) is not None:
        names.append("fold_coverage")
    if getattr(args, "merge_weighting", None) is not None:
        names.append("merge_weighting")
    if getattr(args, "adapter_lr_ratio", None) is not None:
        names.append("adapter_lr")
    if getattr(args, "owner_step_every", None) is not None:
        names.append(ENTRY_OWNER_STEP_EVERY)
    if _momentum_requested(args, ""):
        names.append(ENTRY_OUTER_MOMENTUM)
    if _momentum_requested(args, "avg_"):
        names.append(ENTRY_OUTER_MOMENTUM_AVG)
    if args.checkpoint_step is not None:
        names.append(ENTRY_CHECKPOINT)
    if any(v is not None for v in (args.hold_ahead_steps, args.accum_multiplier, args.accum_freeze)) or args.pause:
        names.append(ENTRY_GOVERNOR)
    if args.log_every is not None or args.extra_keys:
        names.append(ENTRY_LOG)
    if getattr(args, "profile_steps", None) is not None:
        names.append(ENTRY_PROFILE)
    if getattr(args, "force_keyframe", None) or getattr(args, "resync", None):
        names.append(ENTRY_EXPERT_REPAIR)
    if any(getattr(args, k, None) is not None for k in
           ("lr_multiplier", "lr_multiplier_relative", "lr_expert_multiplier", "lr_shape", "lr_horizon_tokens", "lr_min_ratio")):
        names.append(ENTRY_LR)
    if getattr(args, "family_lr", None):
        names.append("family_lr")
    if getattr(args, "wd_multiplier", None) is not None:
        names.append(ENTRY_WD)
    if _clip_requested(args):
        names.append(ENTRY_CLIP)
    if getattr(args, "density", None) is not None or getattr(args, "density_avg", None) is not None:
        names.append(ENTRY_DENSITY)
    if getattr(args, "hysteresis", None) is not None:
        names.append(ENTRY_TERNARY_HYSTERESIS)
    if getattr(args, "adapter_reseed", None) is not None:
        names.append(ENTRY_ADAPTER_RESEED)
    if getattr(args, "adapter_grad_correction", None) is not None:
        names.append(ENTRY_ADAPTER_GRAD_CORRECTION)
    if args.entries_json:
        extra = json.loads(Path(args.entries_json).read_text(encoding="utf-8"))
        if not isinstance(extra, Mapping):
            raise PushError("--entries-json must hold a JSON object of entries")
        names.extend(str(k) for k in extra if str(k) not in names)
    return names


def build_lr_entry(args, *, current: Mapping | None, common: Mapping, out: Callable[[str], None] = print) -> dict:
    """The ``lr`` entry of a ``set``: a FIELD-LEVEL edit of the live lr entry
    (``current`` = the still-active entry carried from the fleet's document,
    as a raw dict, or None).  Fields this invocation does not name --
    multiplier, expert_multiplier, shape/horizon/min_ratio AND the expiry --
    are inherited, so a second cut (``--lr-multiplier-relative 0.7``) keeps
    the first cut's schedule override and its expiry past the anneal end.
    ``--lr-multiplier-relative F`` multiplies the CURRENT multiplier (1.0
    when none is live): 0.7 x 0.7 = 0.49, written as the absolute value."""
    current = dict(current or {})
    fields: dict = {}
    inherited: list[str] = []
    base_mult = current.get("multiplier")
    base_mult = 1.0 if base_mult is None else float(base_mult)
    absolute = getattr(args, "lr_multiplier", None)
    relative = getattr(args, "lr_multiplier_relative", None)
    if absolute is not None and relative is not None:
        raise PushError("--lr-multiplier and --lr-multiplier-relative are mutually exclusive")
    if absolute is not None:
        fields["multiplier"] = float(absolute)
        out(f"lr multiplier: {base_mult:.6g} -> {fields['multiplier']:.6g} (absolute)")
    elif relative is not None:
        rel = float(relative)
        if not math.isfinite(rel) or rel <= 0.0:
            raise PushError("--lr-multiplier-relative must be a positive finite number")
        fields["multiplier"] = base_mult * rel
        out(f"lr multiplier: current {base_mult:.6g} x {rel:.6g} = {fields['multiplier']:.6g} (absolute value written)")
    elif current.get("multiplier") is not None:
        fields["multiplier"] = float(current["multiplier"])
        inherited.append("multiplier")
    for flag, key in (("lr_expert_multiplier", "expert_multiplier"), ("lr_shape", "shape"),
                      ("lr_horizon_tokens", "horizon_tokens"), ("lr_min_ratio", "min_ratio")):
        value = getattr(args, flag, None)
        if value is not None:
            fields[key] = str(value) if key == "shape" else float(value)
        elif current.get(key) is not None:
            fields[key] = current[key]
            inherited.append(key)
    expiry = _entry(expires_step=getattr(args, "lr_expires_step", None), ttl_s=getattr(args, "lr_ttl_s", None))
    if not expiry:
        expiry = dict(common)
    if not expiry:
        expiry = _entry(expires_step=current.get("expires_step"), ttl_s=current.get("ttl_s"))
        if expiry:
            inherited.append("expiry")
    if inherited:
        out(f"lr entry: inherited from the live entry: {inherited} (expiry={expiry or 'none'})")
    return {**fields, **expiry}


_CLIP_GDN2_TINY_FIELDS = {
    "mode": "str", "reset_on": "str", "relax_steps": "int",
    "mult": "float", "value": "float", "relax_mult": "float",
}
_CLIP_OTHER_FIELDS = {"mode": "str", "value": "float"}


def _clip_requested(args) -> bool:
    return bool(getattr(args, "clip", None) or getattr(args, "clip_clear_family", None))


def _clip_field_kinds(family: str) -> dict[str, str]:
    if family == "gdn2_tiny":
        return _CLIP_GDN2_TINY_FIELDS
    return _CLIP_OTHER_FIELDS


def _parse_clip_family_name(name: str, *, flag: str) -> str:
    from mesh.runtime.runtime_controls import CLIP_FAMILY_ALIASES
    family = str(name).strip()
    family = CLIP_FAMILY_ALIASES.get(family, family)
    if family not in CLIP_FAMILIES:
        raise PushError(f"{flag}: unknown family {family!r}")
    return family


def _parse_clip_assignment(text: str) -> tuple[str, str, object]:
    raw = str(text).strip()
    left, sep, value_text = raw.partition("=")
    if not sep or "." not in left:
        raise PushError(f"--clip expects FAMILY.FIELD=VALUE, got {text!r}")
    family, field = left.split(".", 1)
    family, field, value_text = family.strip(), field.strip(), value_text.strip()
    family = _parse_clip_family_name(family, flag="--clip")
    kinds = _clip_field_kinds(family)
    if field not in kinds:
        raise PushError(f"--clip: unknown field {family}.{field}")
    kind = kinds[field]
    if kind == "int":
        if not re.fullmatch(r"[+-]?\d+", value_text):
            raise PushError(f"--clip {family}.{field} must be an integer, got {value_text!r}")
        return family, field, int(value_text)
    if kind == "float":
        try:
            number = float(value_text)
        except ValueError as exc:
            raise PushError(f"--clip {family}.{field} must be a float, got {value_text!r}") from exc
        return family, field, number
    return family, field, value_text


def _canonical_clip_entry(parsed) -> dict:
    """Specified families in canonical spec form, plus a set expiry."""
    rendered: dict = {}
    for family in CLIP_FAMILIES:
        value = getattr(parsed, family)
        if value is not None:
            rendered[family] = dict(value)
    rendered.update(_entry(expires_step=parsed.expires_step, ttl_s=parsed.ttl_s))
    return rendered


def build_clip_entry(args, *, current: Mapping | None, common: Mapping,
                     out: Callable[[str], None] = print, validate: bool = True) -> dict | None:
    """The ``clip`` entry of a ``set``: a FIELD-LEVEL edit of the live clip entry.

    ``current`` is that entry's raw dict (None families skipped), or None on
    the pre-collect provisional pass (``validate=False``). Family clears
    apply first, then ``--clip FAMILY.FIELD=VALUE`` merges into the family
    object, so an edit of one field keeps the family's other fields and
    every family not named. ``parse_entry`` runs only when ``validate`` is
    set, and only on that merged entry: a one-field edit is not accepted or
    rejected before the carried fields are present (``mode=abs`` needs the
    carried ``value``). A merged family that is not already present must
    name ``mode``: ``parse_entry`` raises, converted to ``PushError``.
    Returns None when no families remain -- the caller drops the entry the
    same way as ``clear --entry clip``. Expiry follows the lr entry:
    ``--expires-step`` / ``--ttl-s`` win, otherwise the live expiry is kept.
    """
    current_map = {} if current is None else dict(current)
    families: dict[str, dict] = {}
    for family in CLIP_FAMILIES:
        raw = current_map.get(family)
        if raw is None:
            continue
        if not isinstance(raw, Mapping):
            raise PushError(f"clip entry: current {family} must be an object, got {type(raw).__name__}")
        families[family] = dict(raw)

    cleared: list[str] = []
    for name in getattr(args, "clip_clear_family", None) or []:
        family = _parse_clip_family_name(name, flag="--clip-clear-family")
        if family in cleared:
            continue
        cleared.append(family)
        families.pop(family, None)
        out(f"clip family {family}: cleared (seal applies again)")

    edited: dict[str, list[str]] = {}
    for item in getattr(args, "clip", None) or []:
        family, field, value = _parse_clip_assignment(item)
        obj = families.setdefault(family, {})
        old = obj.get(field)
        if old is None and family == "gdn2_tiny" and field in ("mult", "value"):
            old = obj.get("value" if field == "mult" else "mult")
        # ``value`` is an alias of ``mult`` on gdn2_tiny; drop the other key
        # so a one-sided edit cannot disagree with the key it replaces.
        if family == "gdn2_tiny" and field in ("mult", "value"):
            obj.pop("mult", None)
            obj.pop("value", None)
        obj[field] = value
        edited.setdefault(family, []).append(field)
        out(f"clip {family}.{field}: {'unset' if old is None else old} -> {value}")

    if not families:
        out("clip entry removed: no families remain (seal applies again; same as clear --entry clip)")
        return None

    expiry = dict(common)
    inherited: list[str] = []
    if not expiry:
        expiry = _entry(expires_step=current_map.get("expires_step"), ttl_s=current_map.get("ttl_s"))
        if expiry:
            inherited.append("expiry")
    for family in CLIP_FAMILIES:
        if family not in families:
            continue
        named = set(edited.get(family, ()))
        for key in families[family]:
            if key not in named:
                inherited.append(f"{family}.{key}")
    if inherited:
        out(f"clip entry: inherited from the live entry: {inherited} (expiry={expiry or 'none'})")

    raw = {**families, **expiry}
    # The pre-collect pass has no carried family. A mode edit is valid or
    # invalid only together with the fields it keeps (abs needs value), so
    # parse the merged entry on the later call and not this partial one.
    if not validate:
        return raw
    try:
        parsed = parse_entry(ENTRY_CLIP, raw)
    except ControlsError as exc:
        raise PushError(f"clip entry invalid: {exc}") from exc
    return _canonical_clip_entry(parsed)


def warn_lr_expiry(entry: Mapping | None, *, anneal_end_tokens: float | None, tokens_per_step: float | None,
                   out: Callable[[str], None] = print) -> list[str]:
    """Warnings about an ``lr`` entry's expiry versus the sealed anneal end
    (docs/ops/LR_SCHEDULE_NEXT_RUN.md: a lapsed multiplier steps the fleet
    back UP the sealed curve mid-cooldown).  Returns the lines printed."""
    lines: list[str] = []
    if not entry:
        return lines
    expires_step = entry.get("expires_step")
    ttl_s = entry.get("ttl_s")
    if expires_step is None and ttl_s is None:
        lines.append("lr entry has no expiry: it holds through the cooldown until cleared (clear --entry lr)")
    if anneal_end_tokens is not None:
        if expires_step is not None:
            if tokens_per_step is None:
                lines.append(f"WARNING: lr entry expires at step {int(expires_step)} but --tokens-per-step is unknown: "
                             f"cannot check it against the sealed anneal end {float(anneal_end_tokens):.4g} tokens")
            else:
                at_tokens = float(expires_step) * float(tokens_per_step)
                if at_tokens < float(anneal_end_tokens):
                    lines.append(f"WARNING: lr entry expires at step {int(expires_step)} ~= {at_tokens:.4g} tokens, BEFORE the "
                                 f"sealed anneal end {float(anneal_end_tokens):.4g}: a lapsed multiplier steps the fleet back "
                                 "UP the sealed curve mid-cooldown (drop the expiry or move it past the anneal end)")
        if ttl_s is not None:
            lines.append(f"WARNING: lr entry expires by wall clock (ttl_s={float(ttl_s):.6g}); a ttl cannot be checked against "
                         f"the sealed anneal end {float(anneal_end_tokens):.4g} tokens and WILL lapse -- prefer an expires_step "
                         "past the anneal end, or no expiry")
    for line in lines:
        out(line)
    return lines


def build_entries(args, *, checkpoint_step: int | None, current: Mapping | None = None,
                  out: Callable[[str], None] = print) -> dict:
    """The entries THIS invocation writes (raw dicts).  ``current`` = the
    still-active entries carried from the fleet's document (raw dicts) --
    ``lr`` and ``clip`` read it for field-level edits; hysteresis increments its version."""
    entries: dict = {}
    common = _entry(expires_step=args.expires_step, ttl_s=args.ttl_s)
    if getattr(args, "norm_clip_multiplier", None) is not None:
        entries["norm_clip"] = {"multiplier": args.norm_clip_multiplier, **common}
    if "head_policy" in invocation_names(args):
        old = (current or {}).get("head_policy", {})
        period = getattr(args, "restart_every_tokens", None)
        updates = getattr(args, "rewarm_min_updates", None)
        entries["head_policy"] = {
            "restart_every_tokens": old.get("restart_every_tokens", 16_000_000_000) if period is None else period,
            "rewarm_min_updates": old.get("rewarm_min_updates", 16) if updates is None else updates,
            "policy_version": old.get("policy_version", 0) + 1, **common,
        }
    if getattr(args, "fleet_correction_scale", None) is not None:
        entries["fleet_correction_scale"] = {"scale": args.fleet_correction_scale, **common}
    balance_fields = {key: getattr(args, name, None) for key, name in (
        ("owner_coefficient", "owner_coefficient"), ("fleet_optimizer", "fleet_optimizer"),
        ("muon_balance", "muon_balance"))}
    if any(value is not None for value in balance_fields.values()):
        entries["fold_balance"] = {**{k: v for k, v in balance_fields.items() if v is not None}, **common}
    if getattr(args, "fold_ref_rows", None) is not None:
        entries["fold_coverage"] = {"ref_rows": args.fold_ref_rows, **common}
    if getattr(args, "merge_weighting", None) is not None:
        entries["merge_weighting"] = {"mode": args.merge_weighting, **common}
    if getattr(args, "adapter_lr_ratio", None) is not None:
        entries["adapter_lr"] = {"ratio": args.adapter_lr_ratio, **common}
    if getattr(args, "owner_step_every", None) is not None:
        # r37 A6: same shape and expiry rules as adapter_lr; the optimizer
        # applies it at its next window boundary (clear --entry owner_step_every
        # restores the sealed cadence the same way).
        entries[ENTRY_OWNER_STEP_EVERY] = {"every": int(args.owner_step_every), **common}
    if _momentum_requested(args, ""):
        entries[ENTRY_OUTER_MOMENTUM] = _momentum_entry(args, "", common)
    if _momentum_requested(args, "avg_"):
        entries[ENTRY_OUTER_MOMENTUM_AVG] = _momentum_entry(args, "avg_", common)
    if checkpoint_step is not None:
        entry = {"request_step": int(checkpoint_step), **common}
        # a checkpoint request is dead after its step: expire it there by default
        entry.setdefault("expires_step", int(checkpoint_step))
        entries[ENTRY_CHECKPOINT] = entry
    if any(v is not None for v in (args.hold_ahead_steps, args.accum_multiplier, args.accum_freeze)) or args.pause:
        entries[ENTRY_GOVERNOR] = {
            "hold_ahead_steps": args.hold_ahead_steps, "accum_target_multiplier": args.accum_multiplier,
            "accum_freeze": args.accum_freeze, "pause": bool(args.pause), **common,
        }
    if args.log_every is not None or args.extra_keys:
        keys = [k.strip() for k in (args.extra_keys or "").split(",") if k.strip()]
        entries[ENTRY_LOG] = {"log_every": args.log_every, "extra_keys": keys, **common}
    if getattr(args, "profile_steps", None) is not None:
        entries[ENTRY_PROFILE] = {"steps": args.profile_steps, **common}
    if getattr(args, "force_keyframe", None) or getattr(args, "resync", None):
        force = [k.strip() for k in (args.force_keyframe or "").split(",") if k.strip()]
        resync = [k.strip() for k in (args.resync or "").split(",") if k.strip()]
        entries[ENTRY_EXPERT_REPAIR] = {"force_keyframe": force, "resync": resync, **common}
    if getattr(args, "family_lr", None):
        from mesh.runtime.family_lr import parse_family_key
        from mesh.runtime.runtime_controls import LR_FAMILY_ALIASES
        entry = dict((current or {}).get("family_lr", {}))
        for assignment in args.family_lr:
            try:
                family, raw = assignment.split("=", 1)
                value = float(raw)
                base, sep, layer = family.partition("@")
                family = LR_FAMILY_ALIASES.get(base, base) + sep + layer
                parse_family_key(family)
            except ValueError as exc:
                raise PushError("--family-lr requires FAMILY=X with a known family or GDN2 family@layer scope") from exc
            if not math.isfinite(value) or not 0 < value <= 4:
                raise PushError("--family-lr requires a known family and multiplier in (0, 4]")
            entry[family] = value
        entries["family_lr"] = {**entry, **common}
    if getattr(args, "wd_multiplier", None) is not None:
        entries[ENTRY_WD] = {"multiplier": args.wd_multiplier, **common}
    if ENTRY_LR in invocation_names(args):
        entries[ENTRY_LR] = build_lr_entry(args, current=(current or {}).get(ENTRY_LR), common=common, out=out)
    if _clip_requested(args):
        # ``current is None`` is the pre-collect provisional pass. The clip
        # entry is parsed only on the later call, after this merge.
        clip_current = None if current is None else (current.get(ENTRY_CLIP) or {})
        built = build_clip_entry(args, current=clip_current, common=common, out=out, validate=current is not None)
        if built is not None:
            entries[ENTRY_CLIP] = built
    if getattr(args, "hysteresis", None) is not None:
        previous = (current or {}).get(ENTRY_TERNARY_HYSTERESIS, {})
        entries[ENTRY_TERNARY_HYSTERESIS] = {
            "margin": args.hysteresis, "policy_version": int(previous.get("policy_version", 0)) + 1, **common,
        }
    # T8 adapter switches carry no expiry (the parser refuses one): sealed
    # values return through `clear --entry adapter_reseed|adapter_grad_correction`.
    if getattr(args, "adapter_reseed", None) is not None:
        entries[ENTRY_ADAPTER_RESEED] = {"mode": str(args.adapter_reseed)}
    if getattr(args, "adapter_grad_correction", None) is not None:
        entries[ENTRY_ADAPTER_GRAD_CORRECTION] = {"mode": str(args.adapter_grad_correction)}
    density_fields = {}
    if getattr(args, "density", None) is not None:
        density_fields["rda"] = float(args.density)
    if getattr(args, "density_avg", None) is not None:
        density_fields["avg"] = float(args.density_avg)
    if density_fields:
        entries[ENTRY_DENSITY] = {**density_fields, **common}
    if args.entries_json:
        extra = json.loads(Path(args.entries_json).read_text(encoding="utf-8"))
        if not isinstance(extra, Mapping):
            raise PushError("--entries-json must hold a JSON object of entries")
        for name, value in extra.items():
            entries[str(name)] = value
    return entries


def carry_entries(base: ControlsDocument | None, *, now: float, issued_at_epoch: float | None,
                  step: int | None) -> tuple[dict, dict[str, str]]:
    """The still-active entries of the fleet's current document as raw
    dicts, re-based onto the NEW document's ``issued_at``: a ``ttl_s`` is
    rewritten to the seconds left until its ORIGINAL deadline (the merged
    document must not restart an expiry clock), an entry past its deadline
    or past ``expires_step`` (``step`` = the fleet's max step when known) is
    dropped.  Returns ``(entries, dropped: name -> reason)``."""
    carried: dict = {}
    dropped: dict[str, str] = {}
    if base is None:
        return carried, dropped
    base_issued = base.issued_at_epoch
    for name, entry in base.entries.items():
        raw = entry_to_dict(entry)
        if entry.expires_step is not None and step is not None and int(step) > int(entry.expires_step):
            dropped[name] = f"expired: expires_step={int(entry.expires_step)} < fleet step {int(step)}"
            continue
        if entry.ttl_s is not None:
            if base_issued is None:
                dropped[name] = "ttl_s without a parseable issued_at"
                continue
            deadline = float(base_issued) + float(entry.ttl_s)
            if float(now) > deadline:
                dropped[name] = f"expired: ttl deadline {deadline:.0f} < now {float(now):.0f}"
                continue
            anchor = float(issued_at_epoch) if issued_at_epoch is not None else float(now)
            remaining = deadline - anchor
            if remaining <= 0.0:
                dropped[name] = "expired: ttl deadline before the new issued_at"
                continue
            raw["ttl_s"] = round(remaining, 3)
        carried[name] = raw
    return carried, dropped


def merge_entries(carried: Mapping, new: Mapping, *, remove: Sequence[str] = ()) -> dict:
    """``carried`` (the still-active fleet entries) minus ``remove``, with
    every entry of ``new`` replacing its namesake; family_lr merges fields
    over its still-active namesake (entry-wide expiry is retained)."""
    merged = {name: dict(value) for name, value in carried.items() if name not in set(remove)}
    for name, value in new.items():
        merged[str(name)] = {**merged.get(str(name), {}), **value} if str(name) == "family_lr" else value
    return merged


def base_document(results: Mapping[int, dict], out: Callable[[str], None] = print) -> ControlsDocument | None:
    """The fleet's current document: the highest-sequence valid file among
    the reachable hosts; a warning names every host holding something else
    (no file, a lower sequence, or different bytes at the same sequence)."""
    best: ControlsDocument | None = None
    best_nid: int | None = None
    for nid, row in sorted(results.items()):
        doc = row.get("file")
        if doc is not None and (best is None or int(doc.sequence) > int(best.sequence)):
            best, best_nid = doc, nid
    if best is None:
        out("current document: none on any host (merging over an empty document)")
        return None
    best_text = render_controls(best)
    differing: list[str] = []
    for nid, row in sorted(results.items()):
        if row.get("error"):
            continue
        doc = row.get("file")
        if doc is None:
            differing.append(f"n{nid}:{'INVALID' if row.get('file_error') else 'absent'}")
        elif int(doc.sequence) != int(best.sequence):
            differing.append(f"n{nid}:seq={doc.sequence}")
        elif render_controls(doc) != best_text:
            differing.append(f"n{nid}:seq={doc.sequence}(different bytes)")
    out(f"current document: n{best_nid} sequence={best.sequence} entries={sorted(best.entries)}")
    if differing:
        out(f"WARNING: hosts holding a different document than n{best_nid}'s: {differing} "
            "(the merge is over the highest sequence; every selected host receives the merged document)")
    return best


def divergent_entries(results: Mapping, only: Sequence[str] | None = None) -> dict[str, dict]:
    """Entries PRESENT on two or more reachable hosts with different values: the merged document is written to EVERY
    selected host, so a push over such a set would flatten a deliberate per-node split (2026-09-26: ls_refresh off
    on 8 of 16 owners). An entry absent on a lagging host is not a split -- the merge heals it, as before."""
    per_host = {label: row["file"] for label, row in results.items() if not row.get("error") and row.get("file") is not None}
    names = sorted({name for doc in per_host.values() for name in doc.entries if only is None or name in only})
    out: dict[str, dict] = {}
    for name in names:
        values = {label: repr(doc.entries[name]) for label, doc in per_host.items() if name in doc.entries}
        if len(set(values.values())) > 1:
            out[name] = values
    return out


def refuse_divergent(results: Mapping, allowed, only: Sequence[str] | None = None) -> None:
    """Raise unless every entry that differs across ``results`` (label -> collected row) is named in ``allowed``."""
    divergent = divergent_entries(results, only)
    unacknowledged = sorted(set(divergent) - set(allowed or []))
    if unacknowledged:
        detail = "; ".join(f"{name}: " + ", ".join(f"{label}={v}" for label, v in divergent[name].items())
                           for name in unacknowledged)
        raise PushError(f"the selected hosts hold different values for {unacknowledged} and every host would "
                        f"receive ONE merged document, flattening them ({detail}). Push to each uniform group "
                        "separately (--nodes), or pass --allow-divergent NAME to flatten deliberately")


def load_current(path: str | os.PathLike) -> ControlsDocument:
    try:
        return parse_controls_text(Path(path).read_bytes())
    except (OSError, ControlsError) as exc:
        raise PushError(f"--current {path}: {type(exc).__name__}: {exc}") from exc


def build_document(entries: Mapping, *, sequence: int, note: str, issued_at: str) -> ControlsDocument:
    try:
        return parse_controls_document({
            "schema": 1, "sequence": int(sequence), "issued_at": issued_at, "note": note, "entries": dict(entries),
        })
    except ControlsError as exc:
        raise PushError(f"document invalid: {exc}") from exc


def plan_fold_cadence(entries: dict, carried: Mapping, *, context: Mapping | None,
                      max_tokens: int | None, subset: bool = False, clear_requested: bool = False) -> dict:
    """Validate changes against the run's durable state. A clear is a new epoch."""
    old_entry, new_entry = carried.get("fold_cadence"), entries.get("fold_cadence")
    if old_entry == new_entry and not clear_requested:
        return entries
    if subset:
        raise PushError("fold_cadence must target the entire fleet; --nodes is refused")
    if context is None or max_tokens is None:
        raise PushError("fold_cadence needs --fold-cadence-context (run fold_cadence_state.json) and every host's --log-path")
    from dataclasses import asdict, replace
    from mesh.model.federated_relora import FederatedReLoRAConfig
    from mesh.runtime.fold_cadence import FoldPolicyState, stage_schedule
    try:
        values = dict(context["config"])
        # Runtime state is JSON; restore tuple-valued sealed config fields
        # before the dataclass validates them (e.g. macro flip audit lags).
        for name, default in asdict(FederatedReLoRAConfig()).items():
            if isinstance(default, tuple) and name in values:
                values[name] = tuple(values[name])
        config = FederatedReLoRAConfig(**values)
        saved = context["fold_cadence"]
        sealed = saved["sealed"]
        state = FoldPolicyState(replace(config, fold_every_tokens=sealed["fold_every_tokens"],
                                       fold_min_steps=sealed["min_steps"]))
        state.restore(saved)
        if old_entry and old_entry.get("phase") == "prepare" and new_entry is not None:
            if all(new_entry.get(k) == old_entry[k] for k in ("fold_every_tokens", "min_steps", "policy_version", "activate_at_tokens")):
                return {**entries, "fold_cadence": {**old_entry, "phase": "commit"}}
        old = state.policies[-1]
        if old.activate_at_tokens > max_tokens:
            raise ValueError("a fold policy is already pending; wait for its activation")
        old_config = replace(config, fold_every_tokens=old.fold_every_tokens, fold_min_steps=old.min_steps,
                             fold_every=max(1, round(old.fold_every_tokens / config.tokens_per_step_ref)))
        cadence = stage_schedule(old_config, context["accum"])["window_tokens"]
        if new_entry is None:
            origin = old.activate_at_tokens
            new_entry = {"fold_every_tokens": sealed["fold_every_tokens"], "min_steps": sealed["min_steps"],
                         "policy_version": old.policy_version + 1,
                         "activate_at_tokens": origin + ((max_tokens + 2 * cadence - origin + cadence - 1) // cadence) * cadence,
                         "publish_tokens": max_tokens, "old_policy_version": old.policy_version,
                         "old_origin_tokens": origin, "old_window_tokens": cadence}
        elif "publish_tokens" not in new_entry:
            # Operator input is the four policy fields; the push stamps the
            # observed publication tokens and sealed old-schedule witness.
            new_entry = {**new_entry, "publish_tokens": max_tokens, "old_policy_version": old.policy_version,
                         "old_origin_tokens": old.activate_at_tokens, "old_window_tokens": cadence}
        if new_entry["publish_tokens"] < max_tokens:
            raise ValueError("fold_cadence publish_tokens is behind the observed fleet maximum")
        # A future publish stamp is also invalid: it is a witness, not a knob.
        if new_entry["publish_tokens"] != max_tokens:
            raise ValueError("fold_cadence publish_tokens must equal the observed fleet maximum")
        state.stage(new_entry, config, context["accum"])
        proposed = replace(config, fold_every_tokens=new_entry["fold_every_tokens"], fold_min_steps=new_entry["min_steps"],
                           fold_every=max(1, round(new_entry["fold_every_tokens"] / config.tokens_per_step_ref)))
        for accum in config.cadence_stage_counts or (config.cadence_accum_ref,):
            schedule = stage_schedule(proposed, accum)
            lag = schedule["reanchor_versions"] or int(context.get("reanchor_lag", 6))
            if 2 * lag * schedule["cadence_steps"] > int(context.get("publish_deadline_steps", 1600)):
                raise ValueError(f"fold_cadence publish deadline too short at accum {accum}")
    except (ValueError, KeyError, TypeError) as exc:
        raise PushError(f"fold_cadence refused: {exc}") from exc
    return {**entries, "fold_cadence": new_entry}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# --------------------------------------------------------------------------
# the driver
# --------------------------------------------------------------------------


class Pusher:
    def __init__(self, targets: Sequence[Target], *, controls_template: str | None, log_template: str | None,
                 transport, out: Callable[[str], None] = print, dry_run: bool = False) -> None:
        self.targets = list(targets)
        self.controls_template = controls_template
        self.log_template = log_template
        self.transport = transport
        self.out = out
        self.dry_run = bool(dry_run)

    def _paths(self, t: Target) -> tuple[str, str | None]:
        if t.role == "home_syncer":
            return controls_path_for(t, None), None
        return controls_path_for(t, self.controls_template), log_path_for(t, self.log_template)

    def collect(self) -> dict[int, dict]:
        """Per node: the remote file, last applied line and last step."""
        results: dict[int, dict] = {}
        for t in self.targets:
            path, log = self._paths(t)
            rc, stdout, stderr = self.transport.run(t, show_cmd(path, log))
            row = {"target": t, "path": path, "log": log, "rc": rc, "error": ""}
            if rc != 0:
                row["error"] = (stderr or stdout).strip()[:200] or f"exit {rc}"
                row.update(file=None, file_error="", applied=None, step=None)
            else:
                row.update(parse_remote_output(stdout))
            results[t.node_id] = row
        return results

    def show(self) -> int:
        results = self.collect()
        bad = 0
        for nid, row in sorted(results.items()):
            t = row["target"]
            if row["error"]:
                bad += 1
                self.out(f"n{nid:<3} {t.alias:<16} UNREACHABLE {row['error']}")
                continue
            doc = row["file"]
            file_txt = (f"file_seq={doc.sequence} entries={sorted(doc.entries)}" if doc else
                        (f"file=INVALID({row['file_error']})" if row["file_error"] else "file=absent"))
            applied = row["applied"] or {}
            app_txt = (f"applied_seq={applied.get('sequence')} step={applied.get('step')} "
                       f"active={sorted((applied.get('active') or {}).keys())}" if applied else "applied=none")
            step_txt = f"last_step={row['step']}" if row["step"] is not None else "last_step=?"
            repair_txt = f" repair=[{row['repair']}]" if row.get("repair") else ""
            self.out(f"n{nid:<3} {t.alias:<16} {file_txt} {app_txt} {step_txt}{repair_txt}")
        return 2 if bad else 0

    def max_sequence(self, results: Mapping[int, dict]) -> int:
        seqs = [0]
        for row in results.values():
            doc = row.get("file")
            if doc is not None:
                seqs.append(int(doc.sequence))
            applied = row.get("applied") or {}
            try:
                seqs.append(int(applied.get("sequence") or 0))
            except (TypeError, ValueError):
                pass
        return max(seqs)

    def max_step(self, results: Mapping[int, dict]) -> int | None:
        steps = [int(row["step"]) for row in results.values() if row.get("step") is not None]
        return max(steps) if steps else None

    def write(self, doc: ControlsDocument) -> int:
        # Also protects launch helpers that invoke Pusher directly.
        refuse_lambda_momentum(doc.entries, any(
            str((t.env or {}).get("MESH_LAMBDA_SEAL", "")).strip() == "1" for t in self.targets))
        text = render_controls(doc)
        self.out("document:")
        for line in text.rstrip("\n").splitlines():
            self.out("  " + line)
        failures = 0
        for t in self.targets:
            path, _log = self._paths(t)
            cmd = write_cmd(path, text)
            if self.dry_run:
                self.out(f"DRY-RUN n{t.node_id} {t.alias} {t.target}:{t.port} -> {path}")
                self.out(f"  ssh -p {t.port} {t.target} {shlex.quote(cmd)[:160]}...")
                continue
            rc, stdout, stderr = self.transport.run(t, cmd)
            if rc != 0:
                failures += 1
                self.out(f"n{t.node_id} {t.alias}: WRITE FAILED rc={rc} {(stderr or stdout).strip()[:200]}")
                continue
            verify = parse_remote_output(stdout)["verify"]
            if verify != text.encode("utf-8"):
                failures += 1
                self.out(f"n{t.node_id} {t.alias}: VERIFY MISMATCH at {path}")
                continue
            self.out(f"n{t.node_id} {t.alias}: written {path} sequence={doc.sequence}")
        return 2 if failures else 0

    def verify_density(self, doc, *, timeout_s=60.0):
        pending = [t for t in self.targets if t.role == 'home_syncer']
        if self.dry_run:
            for t in pending:
                self.out(f"DRY-RUN verify {t.alias}: {Path(self._paths(t)[0]).parent}/density.json")
            return 0
        deadline = time.monotonic() + timeout_s
        admitted = []
        while pending:
            for t in list(pending):
                path = str(Path(self._paths(t)[0]).parent / 'density.json')
                rc, stdout, _ = self.transport.run(t, read_cmd(path))
                try:
                    raw = next(line[5:] for line in stdout.splitlines() if line.startswith('FILE '))
                    payload = json.loads(base64.b64decode(raw))
                except (ValueError, StopIteration):
                    continue
                if rc == 0 and density_acknowledged(payload, doc, t):
                    self.out(f"{t.alias}: density policy verified sequence={doc.sequence}")
                    admitted.extend(payload['fragments'])
                    pending.remove(t)
            if not pending:
                if len(admitted) != 24 or set(admitted) != {str(f) for f in range(24)}:
                    self.out("density policy verification FAILED: homes do not cover all 24 fragments exactly once")
                    return 2
                return 0
            if time.monotonic() >= deadline:
                self.out("density policy verification FAILED: " + ', '.join(t.alias for t in pending))
                return 2
            time.sleep(min(1.0, max(0, deadline - time.monotonic())))
        return 0

    def write_fold_cadence(self, doc: ControlsDocument, *, ack_timeout_s: float = 180.0) -> int:
        """All trainers prepare before any owner can use the new policy.

        A prepared trainer fences expert capture/admission at the boundary
        until commit. Partial prepare or commit delivery therefore cannot
        produce concurrent old/new accepted fold schedules.
        """
        import time
        raw = doc.to_dict()
        raw["entries"]["fold_cadence"]["phase"] = "prepare"
        prepared = parse_controls_document(raw)
        rc = self.write(prepared)
        if rc:
            self.out("fold_cadence prepare incomplete: no commit sent; prepared lanes fence at activation")
            return rc
        if not self.dry_run:
            from mesh.runtime.fold_cadence import policy_digest
            deadline = time.monotonic() + ack_timeout_s
            version = raw["entries"]["fold_cadence"]["policy_version"]
            digest = policy_digest(raw["entries"]["fold_cadence"])
            while True:
                rows = self.collect()
                missing = [nid for nid, row in rows.items()
                           if row.get("error") or row.get("fleet_tokens") is None
                           or (row.get("fold_ack") or {}).get("sequence") != prepared.sequence
                           or (row.get("fold_ack") or {}).get("policy_version") != version
                           or (row.get("fold_ack") or {}).get("policy_digest") != digest
                           or (row.get("fold_ack") or {}).get("phase") != "prepare"]
                if any(int(row.get("fleet_tokens") or 0) >= raw["entries"]["fold_cadence"]["activate_at_tokens"] for row in rows.values()):
                    self.out("fold_cadence NOT committed: activation reached before fleet prepare acknowledgement; "
                             "lanes remain fenced; publish a new version at a future boundary")
                    return 2
                if not missing:
                    break
                if time.monotonic() >= deadline:
                    self.out(f"fold_cadence NOT committed: missing trainer prepare acknowledgements {missing}; "
                             "prepared lanes stay fenced at activation; retry before activation or publish a new version")
                    return 2
                self.out(f"fold_cadence waiting for trainer prepare acknowledgements {missing}")
                time.sleep(2)
        raw["sequence"] = prepared.sequence + 1
        raw["entries"]["fold_cadence"]["phase"] = "commit"
        return self.write(parse_controls_document(raw))


def _sequence_arg(value: str) -> int | str:
    if value == "auto":
        return "auto"
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError("--sequence is a positive integer or 'auto'")
    return int(value)


def _checkpoint_arg(value: str) -> int | str:
    if value == "auto":
        return "auto"
    if not value.isdigit():
        raise argparse.ArgumentTypeError("--checkpoint-step is a step or 'auto'")
    return int(value)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mapping", help="mapping JSON (list of node rows)")
    src.add_argument("--wrappers", help="generator WRAPPERS.json")
    src.add_argument("--dyn", action="store_true",
                     help="write T-44/T-45 to the control store (no SSH)")
    ap.add_argument("--endpoints", help="comma-separated control-store URLs (--dyn)")
    ap.add_argument("--run-id", help="32 lowercase hex run id (--dyn)")
    ap.add_argument("--run-genesis-id", help="32 lowercase hex run genesis id (--dyn)")
    ap.add_argument("--lineage-id", help="32 lowercase hex lineage id (--dyn)")
    ap.add_argument("--supervisor-peer", help="hex peer id; this CLI's supervisor candidate (--dyn writes)")
    ap.add_argument("--certificate-digest", default=None,
                    help="hex certificate digest for the supervisor election (default 32 zero bytes)")
    ap.add_argument("--root-pubkey", help="32-byte image root verify key (--dyn writes)")
    ap.add_argument("--cluster-genesis", help="root-signed ClusterGenesis envelope (--dyn writes)")
    ap.add_argument("--control-service-cert",
                    help="root-signed ControlServiceCert envelope named by that genesis (--dyn writes)")
    ap.add_argument("--request-file", help="prepared dyn request journal (default .mesh-dyn-<run-id>.request.json)")
    ap.add_argument("--effective-tokens", type=int, default=None,
                    help="T-44/T-45 effective token (default: keep the committed token, or 0 on create)")
    ap.add_argument("--nodes", help="comma list: n3, 3 or alias; default every row")
    ap.add_argument("--controls-path", help="remote controls file TEMPLATE ({node_id}, {alias})")
    ap.add_argument("--relays", help="JSON map of all four relay names to SSH service rows")
    ap.add_argument("--syncer-state-dir", help="home state directory TEMPLATE ({alias}); otherwise derived from services/home env")
    ap.add_argument("--density-ack-timeout", type=float, default=60.0)
    ap.add_argument("--log-path", help="remote trainer log TEMPLATE ({node_id}, {alias})")
    ap.add_argument("--lambda", dest="lambda_sealed", action="store_true",
                    help="lambda target: refuse live momentum entries, including inherited entries")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ssh-timeout", type=float, default=60.0)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--sequence", type=_sequence_arg, default="auto")
        p.add_argument("--note", default="")
        p.add_argument("--issued-at", default="now", help="ISO-8601 or 'now'")
        p.add_argument("--allow-divergent", action="append", default=[], metavar="NAME",
                       help="allow flattening an entry whose value differs across the selected hosts (repeatable)")
        p.add_argument("--fold-cadence-context", help="run fold_cadence_state.json; required for fold policy set/clear")

    s = sub.add_parser("set", help="MERGE the given entries into the fleet's current document (every other still-active entry is kept)")
    common(s)
    s.add_argument("--replace", action="store_true",
                   help="write ONLY the entries of this invocation (drops every other live entry: the pre-2026-09-16 semantics)")
    s.add_argument("--current", default=None,
                   help="local copy of the fleet's current document to merge over (default: read from the hosts)")
    s.add_argument("--ttl-s", type=float, default=None, help="every entry OF THIS INVOCATION expires after this many seconds")
    s.add_argument("--expires-step", type=int, default=None, help="every entry OF THIS INVOCATION expires after this step")
    s.add_argument("--momentum-mu", type=float, default=None)
    s.add_argument("--momentum-floor", type=float, default=None)
    s.add_argument("--momentum-force", action="store_true")
    s.add_argument("--momentum-reset", action="store_true")
    s.add_argument("--momentum-cap-mult", type=float, default=None,
                   help="outer_momentum: multiply the coupled momentum cap ratio (0 < X <= 8; homes, next version)")
    s.add_argument("--momentum-avg-mu", type=float, default=None)
    s.add_argument("--momentum-avg-floor", type=float, default=None)
    s.add_argument("--momentum-avg-force", action="store_true")
    s.add_argument("--momentum-avg-reset", action="store_true")
    s.add_argument("--momentum-avg-cap-mult", type=float, default=None,
                   help="outer_momentum_avg: multiply the avg class's momentum cap ratio (0 < X <= 8)")
    s.add_argument("--checkpoint-step", type=_checkpoint_arg, default=None)
    s.add_argument("--checkpoint-margin", type=int, default=DEFAULT_CHECKPOINT_MARGIN)
    s.add_argument("--hold-ahead-steps", type=int, default=None)
    s.add_argument("--accum-multiplier", type=float, default=None)
    s.add_argument("--accum-freeze", type=int, default=None)
    s.add_argument("--pause", action="store_true")
    s.add_argument("--profile-steps", type=int, default=None, help="rank-0 host/torch profile window (1..1000 optimizer steps)")
    s.add_argument("--log-every", type=int, default=None)
    s.add_argument("--extra-keys", default=None)
    s.add_argument("--entries-json", default=None, help="raw entries object merged over the flags")
    s.add_argument("--force-keyframe", default=None,
                   help="comma list of all | owner:N | moeL.expertE: the OWNER of each key mints a fresh keyframe at head+1")
    s.add_argument("--resync", default=None,
                   help="comma list of all | owner:N | moeL.expertE: LEARNERS drop their poison/repair debt and re-root on the relay's head")
    s.add_argument("--lr-expert-multiplier", type=float, default=None, help="expert-lane LR x F on top of --lr-multiplier")
    s.add_argument("--adapter-lr-ratio", type=float, default=None, help="absolute adapter-to-lane LR ratio (0.1..2.5; sealed 1.0)")
    s.add_argument("--owner-step-every", type=int, default=None,
                   help=f"r37 A6: expert-lane optimizer lap every K training steps on the window's mean gradient "
                        f"(1..{OWNER_STEP_EVERY_MAX}; sealed MESH_FEDERATED_RELORA_OWNER_STEP_EVERY, default 1); the optimizer "
                        "applies it when its current window closes, never mid-window "
                        "(clear --entry owner_step_every restores the seal the same way)")
    s.add_argument("--merge-weighting", choices=("uniform", "sqrt", "assignment"))
    s.add_argument("--fleet-correction-scale", type=float,
                   help="fold fleet scale (1.0..32; legacy runs scale fleet AND owner term together)")
    s.add_argument("--owner-coefficient", type=float,
                   help="fold_balance: owner-adapter subtraction coefficient (0..2), separate from the fleet scale")
    s.add_argument("--fleet-optimizer", choices=("linear", "muon"),
                   help="fold_balance: fleet term as a scaled mean (linear) or momentum + polar factor at the owner (muon)")
    s.add_argument("--muon-balance", type=float,
                   help="fold_balance: fleet step norm / owner movement norm under muon (0 < b <= 8)")
    s.add_argument("--fold-ref-rows", type=int,
                   help="fold_coverage: reference effective cohort size; the fold's fleet term is scaled by "
                        "min(1, n_eff / ref), n_eff = 1 / largest merge weight (= rows when equal-weighted; "
                        "see fold_effective_rows in relora_fold_economics). 0 = off; clear --entry "
                        "fold_coverage restores the sealed value")
    s.add_argument("--restart-every-tokens", type=int, help="new heads only (8B..32B)")
    s.add_argument("--rewarm-min-updates", type=int, help="new heads only (8..64)")
    s.add_argument("--norm-clip-multiplier", type=float, help="new fold per-projection norm clip (2..5)")
    s.add_argument("--lr-shape", choices=("cosine", "linear"), default=None, help="schedule override shape (needs --lr-horizon-tokens)")
    s.add_argument("--lr-horizon-tokens", type=float, default=None, help="global-token-clock reading where the override reaches its floor, e.g. 6e12")
    s.add_argument("--lr-min-ratio", type=float, default=None, help="override floor as a fraction of the peak LR (default 0.1)")
    s.add_argument("--family-lr", action="append", default=[], metavar="FAMILY=X", help="field-level family LR edit (repeatable), multiplier (0, 4]")
    s.add_argument("--wd-multiplier", type=float, default=None, help="owner-approved WD coefficient multiplier (0, 4]; clear restores sealed WD")
    s.add_argument("--lr-multiplier", type=float, default=None,
                   help="live learning-rate multiplier, ABSOLUTE (0 < F <= 4; 1.0 = sealed schedule)")
    s.add_argument("--lr-multiplier-relative", type=float, default=None,
                   help="multiply the CURRENTLY LIVE multiplier by F (0.7 on a live 0.7 = 0.49; 1.0 when none is live)")
    s.add_argument("--lr-expires-step", type=int, default=None, help="expiry of the lr entry only (overrides --expires-step)")
    s.add_argument("--lr-ttl-s", type=float, default=None, help="wall-clock expiry of the lr entry only (overrides --ttl-s)")
    s.add_argument("--lr-anneal-end-tokens", type=float, default=None,
                   help="the sealed anneal end from the args file (e.g. 1.0e12): warns when the lr entry's expiry falls before it")
    s.add_argument("--tokens-per-step", type=float, default=None,
                   help="fleet tokens per box step, to convert an expires_step for the --lr-anneal-end-tokens check")
    s.add_argument("--clip", action="append", default=None, metavar="FAMILY.FIELD=VALUE",
                   help="field-level edit of the live clip entry (repeatable). gdn2_tiny: mode, mult "
                        "(value is an alias), relax_steps, relax_mult, reset_on; other families: mode, value. "
                        "relax_steps is an int; mode and reset_on are strings; mult, value and relax_mult are "
                        "floats. Unnamed fields and other families are kept. A family that is not already in "
                        "the entry needs mode in this invocation")
    s.add_argument("--clip-clear-family", action="append", default=None, metavar="FAMILY",
                   help="drop FAMILY from the live clip entry (repeatable) so its seal applies again; "
                        "dropping the last family removes the entry (same as clear --entry clip)")
    s.add_argument("--hysteresis", type=float, default=None,
                   help="owner pair-selection margin in alpha^2 units, applied at each owner's next fold")
    s.add_argument("--adapter-reseed", choices=ADAPTER_RESEED_MODES, default=None,
                   help="learner head reseed at every restart: ga (LoRA-GA gradient-aligned) | zero_b (seeded); "
                        "read at each reset boundary; no expiry (clear --entry adapter_reseed restores the seal); "
                        "on a zero_b-sealed run ga allocates its sample bank at the next reset (one graph recapture)")
    s.add_argument("--adapter-grad-correction", choices=ADAPTER_GRAD_CORRECTION_MODES, default=None,
                   help="learner factor-gradient correction: lorapro | none; read at each box's next adapter step; "
                        "no expiry (clear --entry adapter_grad_correction restores the seal)")
    s.add_argument("--density", type=float, default=None,
                   help="trunk sync density (rda class) as a NEW committed policy at the next trunk boundary (0 < F <= 1)")
    s.add_argument("--density-avg", type=float, default=None,
                   help="sensitive (avg) class density for the same policy (0 < X <= 1; default: keep the current avg)")
    c = sub.add_parser("clear", help="clear the named entries (--entry, repeatable) or everything (--all); the rest stays live")
    common(c)
    c.add_argument("--entry", action="append", default=None, choices=sorted(ENTRY_TYPES),
                   help="entry to clear (repeatable): every other live entry is kept")
    c.add_argument("--all", action="store_true", help="write an empty-entries document (every control off)")
    c.add_argument("--current", default=None,
                   help="local copy of the fleet's current document to clear entries from (default: read from the hosts)")
    sub.add_parser("show", help="each host's file, last runtime_controls_applied line and last step")
    order = sub.add_parser("order", help="T-45 participant order (--dyn only; no SSH)")
    order.add_argument("--participant-id", required=True)
    order.add_argument("--incarnation", type=int, required=True)
    order.add_argument("--participant-term", type=int, required=True)
    order.add_argument("--action", required=True, choices=("drain", "stop", "rejoin"))
    order.add_argument("--reason", default="")
    order.add_argument("--expiry-unix-ms", type=int, required=True)
    order.add_argument("--order-seq", type=int, default=None)
    order.add_argument("--order-id", default=None)
    order.add_argument("--now-ms", type=int, default=None)
    resubmit = sub.add_parser("resubmit", help="submit a prepared T-44/T-45 request again (--dyn)")
    resubmit.add_argument("file")
    receipt = sub.add_parser("receipt", help="query op/q for a prepared request (--dyn)")
    receipt.add_argument("--request", help="prepared request file")
    receipt.add_argument("--q", help="operation key")
    receipt.add_argument("--payload-hash", help="hex sha256 of the stable payload")
    return ap


def _dyn_ids(args) -> tuple[str, str, str, list[str]]:
    from mesh.wire import ids

    endpoints = [item.strip() for item in str(args.endpoints or "").split(",") if item.strip()]
    if not endpoints or not args.run_id or not args.run_genesis_id or not args.lineage_id:
        raise PushError("--dyn requires --endpoints, --run-id, --run-genesis-id and --lineage-id")
    if not all(ids.is_hex32(value) for value in (args.run_id, args.run_genesis_id, args.lineage_id)):
        raise PushError("run ids must be 32 lowercase hex")
    return args.run_id, args.run_genesis_id, args.lineage_id, endpoints


def _dyn_store(endpoints: list[str]):
    from mesh.control.client import EtcdControlStore

    return EtcdControlStore(endpoints, timeout=5.0)


def _journal_path(args) -> Path:
    if getattr(args, "request_file", None):
        return Path(args.request_file)
    return Path(f".mesh-dyn-{args.run_id}.request.json")


def _load_journal(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        body = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise PushError(f"request file: {exc}") from exc
    if not isinstance(body, dict) or body.get("v") != 1 or "q" not in body or "payload_hash" not in body:
        raise PushError("request file is not a dyn request v1")
    return body


def _fsync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _missing_directories(directory: Path) -> list[Path]:
    """Directories that do not exist yet, leaf first."""
    missing: list[Path] = []
    cursor = directory
    while not cursor.exists():
        missing.append(cursor)
        parent = cursor.parent
        if parent == cursor:
            break
        cursor = parent
    return missing


def _save_journal(path: Path, body: dict) -> None:
    """Temp file, flush and fsync, atomic replace, then fsync the parent directory.

    Each directory created for this path is linked first: its parent is fsynced
    before the journal name is published. `_dyn_submit` calls this with state
    ``submitted`` before T-44/T-45.
    """
    parent = path.parent
    created = _missing_directories(parent)
    parent.mkdir(parents=True, exist_ok=True)
    for directory in reversed(created):
        _fsync_directory(directory.parent)
    payload = json.dumps(body, sort_keys=True, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    _fsync_directory(parent)


def _authority_file(path: str, label: str) -> bytes:
    try:
        return Path(path).read_bytes()
    except OSError as exc:
        raise PushError(f"{label}: {exc}") from exc


def _verified_bootstrap(args, binding: dict) -> dict:
    """Root-signed ClusterGenesis body. An unsigned body is not an input."""
    from mesh.control import txn as T
    from mesh.control.genesis import verify_bootstrap_authority
    from mesh.wire.status import DynError

    if not args.root_pubkey or not args.cluster_genesis or not args.control_service_cert:
        raise PushError(
            "--dyn writes require --root-pubkey, --cluster-genesis and --control-service-cert "
            "(root-signed envelopes; an unsigned ClusterGenesis body is not accepted)"
        )
    root = _authority_file(args.root_pubkey, "root pubkey")
    if len(root) != 32:
        raise PushError("bootstrap authority: root pubkey must be 32 bytes")
    try:
        body, _control_pubkey = verify_bootstrap_authority(
            root_pubkey=root,
            cluster_genesis_env=_authority_file(args.cluster_genesis, "cluster genesis"),
            control_service_cert_env=_authority_file(args.control_service_cert, "control-service cert"),
            now_ms=int(time.time() * 1000),
        )
    except T.Refuse as exc:
        raise PushError(f"bootstrap authority: {exc.status.name}: {exc.detail}") from exc
    except DynError as exc:
        raise PushError(f"bootstrap authority: {exc}") from exc
    if any(body.get(key) != binding[key] for key in ("run_genesis_id", "run_id", "lineage_id")):
        raise PushError("bootstrap authority: ClusterGenesis is for another run/lineage")
    return body


def _acquire_supervisor(store, binding: dict, args, *, candidate_guard: Callable[..., None] | None = None,
                        candidate_reads: tuple[str, ...] = ()):
    """Hold this process's own supervisor election for one write (A0-10). Never borrow a live guard."""
    from mesh.control import schema as S
    from mesh.control.lease import Election
    from mesh.wire.status import DynStatus

    if not args.supervisor_peer:
        raise PushError(
            "--dyn writes require --supervisor-peer "
            "(this process acquires the supervisor election; it does not borrow one)"
        )
    try:
        peer = bytes.fromhex(str(args.supervisor_peer))
    except ValueError as exc:
        raise PushError("--supervisor-peer must be hex") from exc
    try:
        digest = bytes.fromhex(str(args.certificate_digest or ("00" * 32)))
    except ValueError as exc:
        raise PushError("--certificate-digest must be hex") from exc
    if len(digest) != 32:
        raise PushError("--certificate-digest must be 32 bytes")
    genesis = _verified_bootstrap(args, binding)
    # Bootstrap (A0-09) is only a verified initial voter. Anyone else needs the
    # projection's candidate compare, injected by the caller. This CLI does not build one.
    if bytes(peer) in genesis["initial_voters"]:
        guard, reads, bootstrap = None, (), genesis
    elif candidate_guard is None:
        raise PushError(
            "supervisor peer is not a verified ClusterGenesis initial voter; "
            "a certified candidate guard is required"
        )
    else:
        if not callable(candidate_guard):
            raise PushError("certified candidate guard must be a callable")
        guard, reads, bootstrap = candidate_guard, tuple(candidate_reads), None
    try:
        election = Election(
            store, S.Partition(binding["run_id"], "services"), "supervisor",
            peer_id=peer, certificate_digest=digest, binding=binding, ttl_s=60,
            candidate_guard=guard, candidate_reads=reads, bootstrap_genesis=bootstrap,
        )
        out, lead = election.acquire()
    except ValueError as exc:
        raise PushError(f"supervisor election: {exc}") from exc
    if lead is None:
        if out.status == DynStatus.REFUSED_STATE:
            detail = f" ({out.detail})" if out.detail else ""
            raise PushError(f"another supervisor is live{detail}")
        detail = f": {out.detail}" if out.detail else ""
        raise PushError(f"supervisor election {out.status.name}{detail}")
    return election, lead


def _release_supervisor(election, lead) -> None:
    out = election.release(lead)
    if not out.ok:
        try:
            lead.keeper.stop(revoke=True)
        except Exception:
            pass
        detail = f": {out.detail}" if out.detail else ""
        raise PushError(f"supervisor release {out.status.name}{detail}")


def _control_journal(binding: dict, doc: ControlsDocument, effective: int) -> dict:
    from mesh.control.controls import DOCUMENT_NAME, runtime_control_ids
    from mesh.wire import cbor, ids

    values, document_bytes = pack_pulled_document(doc)
    values_cid = ids.cid(cbor.encode(values))
    document_cid = ids.cid(document_bytes)
    q, phash = runtime_control_ids(
        binding, DOCUMENT_NAME, int(doc.sequence), int(effective), values_cid, document_cid,
    )
    return {
        "v": 1, "state": "prepared", "kind": "control", "q": q, "sequence": int(doc.sequence),
        "payload_hash": phash.hex(), "run_id": binding["run_id"],
        "run_genesis_id": binding["run_genesis_id"], "lineage_id": binding["lineage_id"],
        "control": {
            "name": DOCUMENT_NAME, "effective_token": int(effective), "control_seq": int(doc.sequence),
            "entries_json_hex": values["entries_json"].hex(), "issued_at": values["issued_at"],
            "note": values["note"], "document_hex": document_bytes.hex(),
        },
    }


def _pinned_order_seq(store, run_id: str, participant_id: str, explicit: int | None) -> int:
    """The sequence this order request will use. Explicit values are not bumped to the successor."""
    if explicit is not None:
        return int(explicit)
    from mesh.control import schema as S
    from mesh.control.controls import ORDER
    from mesh.wire.status import DynError

    partition = S.Partition(run_id, "services")
    row, _ = store.get(partition.key(S.rest("order", participant_id)))
    if row is None:
        return 1
    try:
        prev = ORDER.decode(row.value)
    except DynError as exc:
        raise PushError(str(exc)) from exc
    return int(prev["order_seq"]) + 1


def _order_journal(binding: dict, args, now_ms: int, effective: int, seq: int) -> dict:
    from mesh.control.controls import _order_id_for, order_ids

    chosen = args.order_id or _order_id_for(
        args.participant_id, int(args.incarnation), int(seq), args.action, args.reason, int(args.expiry_unix_ms),
    )
    q, phash = order_ids(
        binding, args.participant_id, int(args.incarnation), int(args.participant_term), args.action,
        args.reason, int(args.expiry_unix_ms), int(effective), seq, chosen,
    )
    return {
        "v": 1, "state": "prepared", "kind": "order", "q": q, "sequence": seq,
        "payload_hash": phash.hex(), "run_id": binding["run_id"],
        "run_genesis_id": binding["run_genesis_id"], "lineage_id": binding["lineage_id"],
        "order": {
            "participant_id": args.participant_id, "incarnation": int(args.incarnation),
            "participant_term": int(args.participant_term), "action": args.action, "reason": args.reason,
            "expiry_unix_ms": int(args.expiry_unix_ms), "effective_token": int(effective),
            "order_seq": int(seq), "order_id": chosen, "now_ms": int(now_ms),
        },
    }


def _journal_binding(body: dict) -> dict:
    """The binding the journal was planned under. A rerun must not substitute a new one."""
    return {
        "v": 1, "run_id": body["run_id"], "run_genesis_id": body["run_genesis_id"],
        "lineage_id": body["lineage_id"],
    }


def _same_binding(body: dict, binding: dict) -> bool:
    return all(body.get(key) == binding[key] for key in ("run_id", "run_genesis_id", "lineage_id"))


def _terminal_refusal(status) -> bool:
    """A definite no. Retry and UNKNOWN_COMMIT keep the journal submitted (A0-17)."""
    from mesh.wire.status import DynStatus

    return status == DynStatus.PAYLOAD_FORK or status == DynStatus.RECORD_REJECTED or status.name.startswith("REFUSED_")


def _journal_blocks(body: dict) -> bool:
    """An unresolved write, or a committed write whose policy refresh has not succeeded."""
    return body.get("state") == "submitted" or body.get("publication") == "pending"


def _publication_is_current(store, run_id: str) -> bool:
    from mesh.control.controls import _publication_current
    from mesh.wire.status import DynError

    try:
        return _publication_current(store, run_id)
    except DynError as exc:
        raise PushError(f"{exc.status.name}: {exc}") from exc


def _committed_receipt(store, run_id: str, q: str, phash: bytes) -> str | None:
    """``txn.get_receipt`` for the original q. None is absence. ``match`` or ``fork``.

    Store failures raise. They do not mark the journal refused or resolved.
    """
    from mesh.control import schema as S
    from mesh.control import txn as T
    from mesh.control.client import AmbiguousCommit, StoreError, StoreUnavailable
    from mesh.wire.status import DynError

    partition = S.Partition(run_id, "services")
    try:
        row, _revision = T.get_receipt(store, partition, q)
    except (StoreUnavailable, StoreError, AmbiguousCommit) as exc:
        raise PushError(f"RETRY_UNAVAILABLE: {exc}") from exc
    except DynError as exc:
        raise PushError(f"{exc.status.name}: {exc}") from exc
    if row is None:
        return None
    try:
        rec = S.OPERATION_RECEIPT.decode(row.value)
    except DynError as exc:
        raise PushError(f"{exc.status.name}: {exc}") from exc
    if rec.get("q") != q:
        raise PushError("RECORD_REJECTED: receipt names another q")
    if rec["payload_hash"] != phash:
        return "fork"
    return "match"


def _mark_publication_pending(body: dict, path: Path) -> None:
    """Durable pending before refresh. A crash here is resumed by resubmit."""
    body["publication"] = "pending"
    body["state"] = "submitted"
    _save_journal(path, body)


def _mark_publication_published(body: dict, path: Path) -> None:
    body["publication"] = "published"
    body["state"] = "resolved"
    _save_journal(path, body)


def _refresh_publication(store, body: dict, path: Path, guard, out: Callable[[str], None]) -> None:
    """T-46 only. Any non-success leaves the journal pending.

    [DECISION] Success is OK (including NOOP) or IDEMPOTENT_REPLAY. Every other
    status, including a definite refusal, leaves publication pending: the control
    or order row is already committed, and resolving the journal would hide it.
    """
    from mesh.control.controls import refresh_policy

    refreshed = refresh_policy(store, body["run_id"], guard, _journal_binding(body))
    if not refreshed.ok:
        raise PushError(
            f"policy refresh {refreshed.status.name}: {refreshed.detail}".rstrip(": ")
        )
    _mark_publication_published(body, path)
    out(f"dyn policy-refresh {refreshed.result} {refreshed.detail}".rstrip())


def _refresh_order_deadline(body: dict, args) -> None:
    """[DECISION] ``now_ms`` is not in the payload hash. A retry with no receipt
    evaluates expiry at this attempt. The saved clock is not reused to admit an
    order that has since expired. An explicit ``--now-ms`` on this invocation
    is that attempt's clock."""
    if body.get("kind") != "order" or body.get("state") != "submitted":
        return
    item = body["order"]
    attempt = int(time.time() * 1000)
    pinned = getattr(args, "now_ms", None)
    if pinned is not None:
        attempt = int(pinned)
    item["now_ms"] = max(int(item["now_ms"]), attempt)


def _submit_prepared(store, guard, body: dict):
    from mesh.control.controls import query_receipt, write_order, write_runtime_control
    from mesh.wire.status import DynStatus

    binding = _journal_binding(body)
    phash = bytes.fromhex(body["payload_hash"])
    queried = query_receipt(store, binding["run_id"], body["q"], phash)
    if queried.status in (DynStatus.IDEMPOTENT_REPLAY, DynStatus.PAYLOAD_FORK):
        return queried
    if queried.status != DynStatus.UNKNOWN_COMMIT:
        return queried
    if body["kind"] == "control":
        item = body["control"]
        values = {
            "entries_json": bytes.fromhex(item["entries_json_hex"]),
            "issued_at": item["issued_at"],
            "note": item["note"],
        }
        return write_runtime_control(
            store, binding["run_id"], binding, guard, item["name"], values, int(item["effective_token"]),
            document_bytes=bytes.fromhex(item["document_hex"]), control_seq=int(item["control_seq"]),
        )
    item = body["order"]
    return write_order(
        store, binding["run_id"], binding, guard, item["participant_id"], int(item["incarnation"]),
        int(item["participant_term"]), item["action"], item["reason"], int(item["expiry_unix_ms"]),
        int(item["effective_token"]), order_seq=int(item["order_seq"]), order_id=item.get("order_id"),
        now_ms=int(item["now_ms"]),
    )


def _replay_published(body: dict, path: Path, out: Callable[[str], None]) -> int:
    _mark_publication_published(body, path)
    out(f"dyn receipt IDEMPOTENT_REPLAY q={body['q']} sequence={body['sequence']} result=OK")
    return 0


def _resume_publication(store, body: dict, path: Path, args, out: Callable[[str], None], *,
                        candidate_guard: Callable[..., None] | None,
                        candidate_reads: tuple[str, ...]) -> int:
    """The original q is committed. Retry only the refresh when PolicyCopy is stale.

    [DECISION] A matching receipt whose orders_cid and controls_cid are already
    current returns IDEMPOTENT_REPLAY and does not elect. A stale policy is
    recorded pending (fsync) before this process acquires the supervisor, and
    only ``refresh_policy`` runs. Acquire failure and any unsuccessful refresh
    leave that pending record in place.
    """
    if _publication_is_current(store, body["run_id"]):
        return _replay_published(body, path, out)
    if args.dry_run:
        out("dry-run: policy refresh not written")
        return 0
    _mark_publication_pending(body, path)
    election, lead = _acquire_supervisor(
        store, _journal_binding(body), args, candidate_guard=candidate_guard, candidate_reads=candidate_reads,
    )
    try:
        _refresh_publication(store, body, path, lead.guard, out)
        out(f"dyn receipt IDEMPOTENT_REPLAY q={body['q']} sequence={body['sequence']} result=OK")
        return 0
    finally:
        _release_supervisor(election, lead)


def _dyn_submit(store, binding, body: dict, path: Path, args, out: Callable[[str], None], *, created: bool,
                candidate_guard: Callable[..., None] | None = None, candidate_reads: tuple[str, ...] = ()) -> int:
    from mesh.wire.status import DynStatus

    del binding  # the journal binding is the one that was hashed
    phash = bytes.fromhex(body["payload_hash"])
    # Resolve op/q before any election or refresh. Absence is not a commit.
    found = _committed_receipt(store, body["run_id"], body["q"], phash)
    if found == "fork":
        body["state"] = "refused"
        body.pop("publication", None)
        _save_journal(path, body)
        raise PushError(f"PAYLOAD_FORK: {body['q']}")
    if found == "match":
        return _resume_publication(
            store, body, path, args, out, candidate_guard=candidate_guard, candidate_reads=candidate_reads,
        )
    # [DECISION] --dyn honors the explicit --lambda seal without host discovery.
    # Resolve the original receipt first; only an uncommitted request is a new write.
    if body["kind"] == "control" and args.lambda_sealed:
        document = parse_controls_text(bytes.fromhex(body["control"]["document_hex"]))
        refuse_lambda_momentum(document.entries, True)
    if args.dry_run:
        out("dry-run: control store not written")
        return 0
    # [DECISION] This process holds its own supervisor election for the write.
    # A live supervisor is a refusal. The journal is persisted only after that
    # election is held, and only then is the identical q submitted. Persistence
    # finishes (temp flush+fsync, replace, parent-directory fsync) before T-44/T-45.
    # Publication stays pending, fsynced, until refresh_policy succeeds. The
    # resolved state is not written before that refresh.
    election, lead = _acquire_supervisor(
        store, _journal_binding(body), args, candidate_guard=candidate_guard, candidate_reads=candidate_reads,
    )
    try:
        _refresh_order_deadline(body, args)
        body["state"] = "submitted"
        _save_journal(path, body)
        result = _submit_prepared(store, lead.guard, body)
        if result.status == DynStatus.UNKNOWN_COMMIT or (not result.ok and not _terminal_refusal(result.status)):
            out(f"dyn {result.status.name} q={body['q']} sequence={body['sequence']} request={path}")
            raise PushError(
                f"{result.status.name} q={body['q']} sequence={body['sequence']} "
                f"(resubmit the identical request; a new sequence was not allocated)"
            )
        if not result.ok:
            body["state"] = "refused"
            body.pop("publication", None)
            _save_journal(path, body)
            _raise_outcome(result)
        _mark_publication_pending(body, path)
        _refresh_publication(store, body, path, lead.guard, out)
        if body["kind"] == "order":
            item = body["order"]
            out(f"dyn order {result.status.name} participant={item['participant_id']} action={item['action']} "
                f"q={body['q']} sequence={body['sequence']}")
        else:
            out(f"dyn control {result.status.name} name={body['control']['name']} term={body['sequence']} "
                f"q={body['q']} request={path}")
        return 0
    finally:
        _release_supervisor(election, lead)


def _dyn_receipt(store, args, out: Callable[[str], None]) -> int:
    from mesh.control.controls import query_receipt
    from mesh.wire.status import DynStatus

    path: Path | None
    body: dict | None
    if args.request:
        path = Path(args.request)
        body = _load_journal(path)
        if body is None:
            raise PushError(f"request file not found: {args.request}")
        q, phash = body["q"], bytes.fromhex(body["payload_hash"])
    elif args.q and args.payload_hash:
        path, body = None, None
        q, phash = args.q, bytes.fromhex(args.payload_hash)
    else:
        path = _journal_path(args)
        body = _load_journal(path)
        if body is None:
            raise PushError("receipt requires --request, or --q and --payload-hash, or a prepared request file")
        q, phash = body["q"], bytes.fromhex(body["payload_hash"])
    result = query_receipt(store, args.run_id, q, phash)
    out(f"dyn receipt status={result.status.name} q={q} result={result.result or '-'} detail={result.detail}")
    if body is not None and path is not None and result.status == DynStatus.IDEMPOTENT_REPLAY and body.get("q") == q:
        # [DECISION] receipt does not elect and does not refresh. A matching
        # receipt records publication pending until PolicyCopy is current, so
        # this query cannot mark a committed-but-unpublished request resolved.
        run_id = body.get("run_id") or args.run_id
        if _publication_is_current(store, run_id):
            _mark_publication_published(body, path)
        else:
            _mark_publication_pending(body, path)
            out(f"dyn publication pending q={q}")
    return 0 if result.status != DynStatus.PAYLOAD_FORK else 1


def _raise_outcome(result) -> None:
    if result.ok:
        return
    detail = f"{result.status.name}: {result.detail}".rstrip(": ")
    raise PushError(detail)


def _load_dyn_document(store, run_id: str):
    from mesh.control.controls import DOCUMENT_NAME, read_control
    from mesh.wire.status import DynError

    try:
        loaded = read_control(store, run_id, DOCUMENT_NAME)
    except DynError as exc:
        raise PushError(str(exc)) from exc
    if loaded is None:
        return None, 0
    row, values = loaded
    if set(values) != {"entries_json", "issued_at", "note"}:
        raise PushError("stored document control is not a trainer document")
    try:
        entries = json.loads(values["entries_json"])
    except (TypeError, ValueError) as exc:
        raise PushError(f"stored entries_json: {exc}") from exc
    payload = {"schema": 1, "sequence": int(row["term"]), "entries": entries}
    if values["issued_at"]:
        payload["issued_at"] = values["issued_at"]
    if values["note"]:
        payload["note"] = values["note"]
    try:
        base = parse_controls_document(payload)
    except ControlsError as exc:
        raise PushError(f"stored document invalid: {exc}") from exc
    return base, int(row["effective_tokens"])


def _plan_dyn_document(args, base: ControlsDocument | None, out: Callable[[str], None]) -> ControlsDocument:
    issued_at = now_iso() if args.issued_at == "now" else str(args.issued_at)
    try:
        issued_epoch = parse_issued_at(issued_at)
    except ControlsError as exc:
        raise PushError(str(exc)) from exc
    next_seq = 1 if base is None else int(base.sequence) + 1
    # An explicit sequence is a replay of that q. Successor checks happen after the receipt (A0-16).
    if args.sequence == "auto":
        sequence = next_seq
    else:
        sequence = int(args.sequence)
        if sequence < 1:
            raise PushError("--sequence starts at 1")
    if getattr(args, "checkpoint_step", None) == "auto":
        raise PushError("--checkpoint-step auto reads host steps; --dyn has no host list")
    carried, dropped = carry_entries(
        base, now=datetime.now(timezone.utc).timestamp(), issued_at_epoch=issued_epoch, step=None,
    )
    remove: list[str] = []
    if args.command == "clear":
        if args.all and args.entry:
            raise PushError("clear: --all and --entry are mutually exclusive")
        if not args.all and not args.entry:
            raise PushError("clear: name the entries to clear (--entry) or pass --all")
        remove = list(dict.fromkeys(args.entry or []))
        entries = {} if args.all else merge_entries(carried, {}, remove=remove)
        if args.all:
            out("clear --all: every entry off")
        else:
            out(f"merge: cleared={[name for name in remove if name in carried]} kept={sorted(entries)} "
                f"dropped_expired={dropped or {}}")
    else:
        if not invocation_names(args):
            raise PushError("set: no entry given (nothing to write)")
        checkpoint_step = None if args.checkpoint_step == "auto" else args.checkpoint_step
        provisional = build_entries(args, checkpoint_step=checkpoint_step, out=lambda _line: None)
        for name, value in provisional.items():
            if name == ENTRY_LR and args.lr_multiplier_relative is not None:
                continue
            if name == ENTRY_CLIP and _clip_requested(args):
                continue
            try:
                parse_entry(name, value)
            except ControlsError as exc:
                raise PushError(f"document invalid: {exc}") from exc
        replace = bool(args.replace)
        new_entries = build_entries(args, checkpoint_step=checkpoint_step, current={} if replace else carried, out=out)
        clip_removed = _clip_requested(args) and ENTRY_CLIP not in new_entries
        remove_now = [ENTRY_CLIP] if clip_removed and not replace else []
        entries = dict(new_entries) if replace else merge_entries(carried, new_entries, remove=remove_now)
        out(f"merge: written={sorted(new_entries)} kept={sorted(n for n in carried if n not in new_entries and n not in remove_now)} "
            f"dropped_expired={dropped or {}}")
    if args.fold_cadence_context:
        raise PushError("fold_cadence host readings are not part of --dyn")
    entries = plan_fold_cadence(
        entries, carried, context=None, max_tokens=None, subset=bool(args.nodes),
        clear_requested=(args.command == "clear" and "fold_cadence" in remove),
    )
    # Real writes check the seal in _dyn_submit, after resolving the original receipt.
    if args.dry_run:
        refuse_lambda_momentum(entries, args.lambda_sealed)
    return build_document(entries, sequence=sequence, note=args.note, issued_at=issued_at)


def _main_dyn(args, out: Callable[[str], None], *, candidate_guard: Callable[..., None] | None = None,
              candidate_reads: tuple[str, ...] = ()) -> int:
    """T-44 / T-45 against the control-store endpoints. No SSH and no host list."""
    from mesh.control.client import StoreError, StoreUnavailable
    from mesh.control.controls import controls_snapshot, orders_snapshot
    from mesh.wire import ids
    from mesh.wire.status import DynError

    run_id, run_genesis_id, lineage_id, endpoints = _dyn_ids(args)
    store = _dyn_store(endpoints)
    binding = {"v": 1, "run_genesis_id": run_genesis_id, "run_id": run_id, "lineage_id": lineage_id}
    try:
        if args.command == "show":
            base, _eff = _load_dyn_document(store, run_id)
            out("dyn document: none" if base is None else render_controls(base))
            snapshot = orders_snapshot(store, run_id)
            out(f"dyn orders_cid={ids.cid(snapshot).hex()} bytes={len(snapshot)}")
            controls = controls_snapshot(store, run_id)
            out(f"dyn controls_cid={ids.cid(controls).hex()} bytes={len(controls)}")
            return 0
        if args.command == "receipt":
            return _dyn_receipt(store, args, out)
        if args.command == "resubmit":
            loaded = _load_journal(Path(args.file))
            if loaded is None:
                raise PushError(f"request file not found: {args.file}")
            if not _same_binding(loaded, binding):
                raise PushError("request file is for another run")
            out(f"dyn resubmit q={loaded['q']} sequence={loaded['sequence']} request={args.file}")
            return _dyn_submit(store, binding, loaded, Path(args.file), args, out, created=False,
                               candidate_guard=candidate_guard, candidate_reads=candidate_reads)
        journal_path = _journal_path(args)
        pending = _load_journal(journal_path)
        if pending is not None and _journal_blocks(pending):
            if not _same_binding(pending, binding):
                raise PushError("unresolved request file is for another run")
            out(f"dyn resubmit unresolved q={pending['q']} sequence={pending['sequence']} "
                f"request={journal_path}")
            if args.dry_run:
                out("dry-run: control store not written")
                return 0
            return _dyn_submit(store, binding, pending, journal_path, args, out, created=False,
                               candidate_guard=candidate_guard, candidate_reads=candidate_reads)
        if args.command == "order":
            if args.dry_run:
                out(f"dry-run order participant={args.participant_id} action={args.action} "
                    f"incarnation={args.incarnation} participant_term={args.participant_term}")
                return 0
            now_ms = int(time.time() * 1000) if args.now_ms is None else int(args.now_ms)
            effective = 0 if args.effective_tokens is None else int(args.effective_tokens)
            seq = _pinned_order_seq(store, run_id, args.participant_id, args.order_seq)
            body = _order_journal(binding, args, now_ms, effective, seq)
            out(f"dyn prepared q={body['q']} sequence={body['sequence']} "
                f"payload={body['payload_hash']} request={journal_path}")
            return _dyn_submit(store, binding, body, journal_path, args, out, created=True,
                               candidate_guard=candidate_guard, candidate_reads=candidate_reads)
        if args.command not in ("set", "clear"):
            raise PushError(f"{args.command} is not a --dyn command")
        base, prev_eff = _load_dyn_document(store, run_id)
        doc = _plan_dyn_document(args, base, out)
        out(render_controls(doc))
        if args.dry_run:
            out("dry-run: control store not written")
            return 0
        effective = prev_eff if args.effective_tokens is None else int(args.effective_tokens)
        body = _control_journal(binding, doc, effective)
        out(f"dyn prepared q={body['q']} sequence={body['sequence']} "
            f"payload={body['payload_hash']} request={journal_path}")
        return _dyn_submit(store, binding, body, journal_path, args, out, created=True,
                           candidate_guard=candidate_guard, candidate_reads=candidate_reads)
    except (StoreUnavailable, StoreError, DynError) as exc:
        raise PushError(str(exc)) from exc


def refuse_lambda_momentum(entries: Mapping, sealed: bool) -> None:
    """Guard flags/JSON and carried documents before any write."""
    if sealed:
        entry = entries.get(ENTRY_LR)
        if entry is not None:
            raw = entry if isinstance(entry, Mapping) else vars(entry)
            # This tool runs outside the target's environment; validate the
            # target seal explicitly, including inherited documents.
            if raw.get("expert_multiplier") not in (None, 1.0):
                raise PushError("lambda seal refuses lr expert_multiplier other than 1.0")
    if sealed and any(name in entries for name in (ENTRY_OUTER_MOMENTUM, ENTRY_OUTER_MOMENTUM_AVG)):
        raise PushError("lambda seal refuses live outer_momentum/outer_momentum_avg; use MESH_OUTER_MOMENTUM_RULE")


def main(argv: Sequence[str] | None = None, *, transport=None, out: Callable[[str], None] = print,
         candidate_guard: Callable[..., None] | None = None, candidate_reads: tuple[str, ...] = ()) -> int:
    """``candidate_guard`` is the projection package's A(candidate relay) compare.

    It is used only when ``--supervisor-peer`` is not an initial voter of the verified
    ClusterGenesis. This process does not construct one.
    """
    args = build_parser().parse_args(argv)
    try:
        if args.command in ("order", "resubmit", "receipt") and not args.dyn:
            raise PushError(f"{args.command} requires --dyn")
        if args.dyn:
            return _main_dyn(args, out, candidate_guard=candidate_guard, candidate_reads=candidate_reads)
        rows = load_targets(args.mapping or args.wrappers)
        targets = select_targets(rows, args.nodes)
        lambda_sealed = args.lambda_sealed or any(
            str((t.env or {}).get("MESH_LAMBDA_SEAL", "")).strip() == "1" for t in targets)
        lambda_sealed = lambda_sealed or home_lambda_sealed(args.mapping or args.wrappers, relays=args.relays)
        if not targets:
            raise PushError("no targets selected")
        pusher = Pusher(
            targets, controls_template=args.controls_path, log_template=args.log_path,
            transport=transport or SshTransport(args.ssh_timeout), out=out, dry_run=args.dry_run,
        )
        for t in targets:
            controls_path_for(t, args.controls_path)  # fail early on an unknown path
        if args.command == "show":
            return pusher.show()
        results: dict[int, dict] | None = None
        sequence = args.sequence
        checkpoint_step = None
        replace = False
        remove: list[str] = []
        named: list[str] = []
        if args.command == "set":
            replace = bool(args.replace)
            if args.checkpoint_step is not None:
                checkpoint_step = args.checkpoint_step
            named = invocation_names(args)
            if not named:
                raise PushError("set: no entry given (nothing to write); use `clear --entry NAME` / `clear --all` to turn controls off")
            # Fail fast on an invalid invocation BEFORE any connection is opened.
            # A relative lr multiplier and a clip field edit are checked only
            # after they merge into the live entry (mode=abs is valid when the
            # carried family already holds value). A whole clip object from
            # --entries-json is still checked here.
            provisional = build_entries(args, checkpoint_step=(None if checkpoint_step == "auto" else checkpoint_step),
                                        out=lambda _line: None)
            refuse_lambda_momentum(provisional, lambda_sealed)
            for name, value in provisional.items():
                if name == "fold_cadence" and "publish_tokens" not in value:
                    from mesh.runtime.fold_cadence import FoldPolicy
                    try:
                        FoldPolicy(**value)
                    except (TypeError, ValueError) as exc:
                        raise PushError(f"document invalid: {exc}") from exc
                    continue
                if name == ENTRY_LR and args.lr_multiplier_relative is not None:
                    continue
                if name == ENTRY_CLIP and _clip_requested(args):
                    continue
                try:
                    parse_entry(name, value)
                except ControlsError as exc:
                    raise PushError(f"document invalid: {exc}") from exc
        else:  # clear
            if args.all and args.entry:
                raise PushError("clear: --all and --entry are mutually exclusive")
            if not args.all and not args.entry:
                raise PushError("clear: name the entries to clear (--entry lr, --entry density, ...) or pass --all "
                                "to turn EVERY control off (a bare clear no longer clears everything)")
            replace = bool(args.all)
            remove = list(dict.fromkeys(args.entry or []))
        current_path = getattr(args, "current", None)
        local_base = load_current(current_path) if current_path is not None else None
        issued_at = now_iso() if args.issued_at == "now" else str(args.issued_at)
        try:
            issued_epoch = parse_issued_at(issued_at)
        except ControlsError as exc:
            raise PushError(str(exc)) from exc
        # A local base permits checking the merged momentum entries even when
        # sequence/checkpoint planning or divergence checks will require reads.
        if local_base is not None and lambda_sealed:
            local_carried, _ = carry_entries(local_base, now=datetime.now(timezone.utc).timestamp(),
                                             issued_at_epoch=issued_epoch, step=None)
            if args.command == "clear":
                local_entries = {} if replace else merge_entries(local_carried, {}, remove=remove)
            else:
                local_entries = {} if replace else dict(local_carried)
                local_entries.update(provisional)
            refuse_lambda_momentum(local_entries, lambda_sealed)
        needs_base = current_path is None and not (args.dry_run and replace and not args.fold_cadence_context)
        # A real write always reads the hosts first: the divergence guard needs every document it would overwrite.
        needs_collect = (sequence == "auto" or checkpoint_step == "auto" or needs_base or bool(args.fold_cadence_context)
                         or not args.dry_run)
        if needs_collect:
            if checkpoint_step == "auto" and not args.log_path:
                raise PushError("--checkpoint-step auto needs --log-path to read each host's step")
            results = pusher.collect()
            unreachable = [f"n{nid}" for nid, row in results.items() if row["error"]]
            if unreachable:
                raise PushError(f"unreachable hosts {unreachable}: refusing to plan a fleet-wide document")
        if sequence == "auto":
            assert results is not None
            sequence = pusher.max_sequence(results) + 1
        max_step = pusher.max_step(results) if results is not None else None
        if checkpoint_step == "auto":
            if max_step is None:
                raise PushError("no host reported a step line; cannot plan --checkpoint-step auto")
            checkpoint_step = plan_checkpoint_step(max_step, margin=int(args.checkpoint_margin))
            out(f"checkpoint plan: fleet max step {max_step} -> request_step {checkpoint_step}")
        # -- the base document (merge semantics) -------------------------------
        base: ControlsDocument | None = None
        # Inspect existing fold policy even for --replace / clear --all.
        if current_path is not None:
            base = local_base
            out(f"current document: {current_path} sequence={base.sequence} entries={sorted(base.entries)}")
        elif results is not None:
            base = base_document(results, out)
        if results is not None:
            refuse_divergent({f"n{nid}": row for nid, row in results.items()}, args.allow_divergent)
        else:
            out("WARNING: dry run without reading the hosts: per-node divergence (e.g. an ls_refresh split) is NOT checked")
        if base is not None and int(sequence) <= int(base.sequence):
            raise PushError(f"sequence {sequence} is not above the current document's {base.sequence}")
        if results is not None and int(sequence) <= pusher.max_sequence(results):
            raise PushError(f"sequence {sequence} is not above the hosts' highest sequence {pusher.max_sequence(results)} "
                            "(a runtime ignores a document that does not advance its sequence)")
        carried, dropped = carry_entries(base, now=datetime.now(timezone.utc).timestamp(), issued_at_epoch=issued_epoch,
                                         step=max_step)
        if args.command == "clear":
            entries = merge_entries(carried, {}, remove=remove)
            if replace:
                entries = {}
                out("clear --all: every entry off (fold_cadence returns through a new epoch)")
            else:
                missing = [name for name in remove if name not in carried]
                if missing:
                    out(f"clear: not in the current document (nothing to clear): {missing}")
                out(f"merge: cleared={[n for n in remove if n in carried]} kept={sorted(entries)} "
                    f"dropped_expired={dropped or {}}")
        else:
            new_entries = build_entries(args, checkpoint_step=checkpoint_step, current={} if replace else carried, out=out)
            # No families left: drop clip the same way as `clear --entry clip`.
            clip_removed = _clip_requested(args) and ENTRY_CLIP not in new_entries
            remove_now = [ENTRY_CLIP] if clip_removed and not replace else []
            entries = merge_entries(carried, new_entries, remove=remove_now) if not replace else dict(new_entries)
            kept = sorted(n for n in carried if n not in new_entries and n not in remove_now) if not replace else []
            replaced = sorted(n for n in new_entries if n in carried)
            note = " (--replace: every other entry dropped)" if replace else ""
            if clip_removed:
                note += " cleared=['clip']"
            out(f"merge: written={sorted(new_entries)} replaced={replaced} kept={kept} dropped_expired={dropped or {}}{note}")
            warn_lr_expiry(entries.get(ENTRY_LR), anneal_end_tokens=args.lr_anneal_end_tokens,
                           tokens_per_step=args.tokens_per_step, out=out)
        context = None
        if args.fold_cadence_context:
            try:
                with open(args.fold_cadence_context) as f:
                    context = json.load(f)
            except (OSError, ValueError) as exc:
                raise PushError(f"cannot read fold cadence context: {exc}") from exc
            if not results or any(row.get("fleet_tokens") is None for row in results.values()):
                raise PushError("fold_cadence requires a fresh fleet token reading from EVERY host")
        entries = plan_fold_cadence(entries, carried, context=context, max_tokens=max((row.get("fleet_tokens") or 0 for row in (results or {}).values()), default=0), subset=bool(args.nodes),
                                   clear_requested=(args.command == "clear" and "fold_cadence" in remove))
        refuse_lambda_momentum(entries, lambda_sealed)
        # Home delivery when THIS push sets or clears a home-syncer entry: density (plus the density.json
        # acknowledgement) or outer_momentum / outer_momentum_avg (the homes are their ONLY consumers; before
        # theta a momentum push reached the trainers only).
        # `clear --all` / `set --replace` rewrite EVERY entry, the home entries included: they reach the homes too.
        touched_home = sorted(n for n in HOME_ENTRIES
                              if replace or (args.command == "set" and n in named)
                              or (args.command == "clear" and n in remove))
        # from the entries the invocation NAMES (flags or --entries-json), not from the density flags alone
        explicit_density = ((args.command == "set" and ENTRY_DENSITY in named)
                            or (args.command == "clear" and ENTRY_DENSITY in remove))
        # --all / --replace: a density.json acknowledgement only when the homes' density actually changes
        # (refined against the homes' own documents once they are read)
        density_delivery = explicit_density or (replace and (ENTRY_DENSITY in carried or ENTRY_DENSITY in entries))
        momentum_delivery = any(n in touched_home
                                for n in (ENTRY_OUTER_MOMENTUM, ENTRY_OUTER_MOMENTUM_AVG))
        if density_delivery or momentum_delivery:
            homes = load_syncer_targets(args.mapping or args.wrappers, relays=args.relays, state_dir=args.syncer_state_dir)
            home_pusher = Pusher(homes, controls_template=None, log_template=None,
                                 transport=pusher.transport, out=out, dry_run=args.dry_run)
            # a real push always reads the homes; a dry run does whenever it already read the fleet (a merging dry
            # run), so it predicts the same guards the real push would apply
            if not args.dry_run or results is not None:
                home_results = home_pusher.collect()
                if any(row['error'] or row['file_error'] for row in home_results.values()):
                    raise PushError("cannot read every home controls document; nothing written")
                home_sequence = home_pusher.max_sequence(home_results)
                if home_sequence > (base.sequence if base is not None else 0):
                    raise PushError("home controls are newer than the trainer base; use --current with the newest document before merging")
                # Homes receive only pushes that touch a home entry (their other entries lag legitimately): guard
                # the touched home entries across the homes (this push overwrites them everywhere) and refuse to
                # change / drop / activate an untouched one (refuse_home_flatten).
                refuse_divergent({f"home:{nid}": row for nid, row in home_results.items()}, args.allow_divergent,
                                 only=tuple(touched_home))
                refuse_home_flatten({f"home:{nid}": row for nid, row in home_results.items()}, entries,
                                    touched_home, args.allow_divergent, new_issued_epoch=issued_epoch)
                if replace and not explicit_density:
                    density_delivery = any(
                        not _same_entry_value(ENTRY_DENSITY, entries.get(ENTRY_DENSITY),
                                              _home_active_entries(row).get(ENTRY_DENSITY),
                                              new_issued_epoch=issued_epoch, home_issued_epoch=_home_issued_epoch(row))
                        for row in home_results.values())
                if args.sequence == 'auto':
                    sequence = max(int(sequence), home_sequence + 1)
                elif int(sequence) <= home_sequence:
                    raise PushError("sequence must exceed every home syncer's controls sequence")
                if args.dry_run:
                    out(f"dry-run: home guards passed for {sorted(t.alias for t in homes)}")
            pusher.targets.extend(homes)
        doc = build_document(entries, sequence=int(sequence), note=args.note, issued_at=issued_at)
        if entries.get("fold_cadence") != carried.get("fold_cadence") and "fold_cadence" in entries:
            # Homes do not participate in the trainer fold-policy prepare vote.
            pusher.targets = targets
            result = pusher.write_fold_cadence(doc)
            if (density_delivery or momentum_delivery) and not result:
                result = home_pusher.write(doc)
                if density_delivery and not result:
                    result = home_pusher.verify_density(doc, timeout_s=args.density_ack_timeout)
            return result
        result = pusher.write(doc)
        if density_delivery:
            verified = pusher.verify_density(doc, timeout_s=args.density_ack_timeout)
            result = result or verified
        return result
    except PushError as exc:
        out(f"error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
