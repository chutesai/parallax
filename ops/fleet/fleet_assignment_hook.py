#!/usr/bin/env python3
"""Coordinator write-back hook: render the next roll's inputs from the LIVE assignment.

One call at the end of ``ops/fleet/owner_failover.py::OwnerSupervisor.tick`` (after the
status is built; additive, exception-safe):

    from ops.fleet import fleet_assignment_hook
    ...
    fleet_assignment_hook.after_tick(self, status)      # last line of tick(), before return

``after_tick`` derives ``fleet_state.json`` (mesh/runtime/fleet_assignment.py) from the
supervisor's plan, launch directory receipts (``failover/<slot>/*``, ``fleet_assignment/*``),
its last-good relay records and this tick's presence status, writes it under
``<launch>/fleet_assignment/fleet_state.json`` (versioned; unchanged digest = no write)
and, whenever the digest CHANGED (adoption ACTIVE, handoff ACTIVE, retirement, joiner
admitted, node departed/evicted, ...), renders the static files for the next roll into the
render directory and appends one line to ``<launch>/fleet_assignment/transitions.jsonl``.

The render directory is a SIBLING of the sealed release (``<release>_live/assignment``):
``ops/a1/release_bundle.verify`` refuses any file added inside the sealed tree and
``<release>/live_generation`` is a sealed file, so nothing is ever written there.

Flags (module docstring of mesh/runtime/fleet_assignment.py):
  MESH_FLEET_ASSIGNMENT_WRITEBACK=1|0     default 1 once the hook is called
  MESH_FLEET_ASSIGNMENT_RENDER_DIR        override the render directory
  MESH_FLEET_ASSIGNMENT_RELEASE_DIR       the sealed release directory (default: the
                                          launch directory's parent when it holds
                                          WRAPPERS.json)
Log lines: ``fleet_assignment_writeback=<changed|unchanged|disabled|error> ...`` with
stable key=value tokens.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mesh.runtime import fleet_assignment as fa  # noqa: E402
from mesh.runtime.owner_assignment import OwnerAssignment  # noqa: E402


def resolve_release_dir(launch_dir: Path, release_dir=None, env=None) -> Path | None:
    env = os.environ if env is None else env
    if release_dir:
        return Path(release_dir)
    raw = env.get("MESH_FLEET_ASSIGNMENT_RELEASE_DIR", "")
    if raw:
        return Path(raw)
    parent = Path(launch_dir).resolve().parent
    if (parent / "WRAPPERS.json").exists():
        return parent
    if (Path(launch_dir) / "WRAPPERS.json").exists():
        return Path(launch_dir)
    return None


def resolve_render_dir(launch_dir: Path, release_dir: Path | None, render_dir=None, env=None) -> Path:
    env = os.environ if env is None else env
    if render_dir:
        return Path(render_dir)
    raw = env.get("MESH_FLEET_ASSIGNMENT_RENDER_DIR", "")
    if raw:
        return Path(raw)
    if release_dir is not None:
        release_dir = Path(release_dir)
        return release_dir.with_name(release_dir.name + "_live") / "assignment"
    return Path(launch_dir) / fa.STATE_DIR / "render"


def assignment_identity(plan) -> tuple[str, str]:
    """(run_id, generation) the relay records carry (mirrors start_line.assignment_identity)."""
    run_id = str(plan.get("assignment_run_id") or "")
    if not run_id:
        for member in plan.get("members", {}).values():
            run_id = str(member.get("required_env", {}).get("MESH_FEDERATED_RELORA_RUN_ID", "") or "")
            if run_id:
                break
    return run_id or str(plan.get("run_id", "")), str(plan.get("assignment_generation") or plan.get("generation", ""))


def build_inputs(launch_dir: Path, *, plan=None, active=None, pending=None, status=None, release_dir=None,
                 members=None, retired_composers=None, heads=None) -> fa.FleetInputs:
    launch_dir = Path(launch_dir)
    wrappers = roster_json = None
    if release_dir is not None:
        release_dir = Path(release_dir)
        if (release_dir / "WRAPPERS.json").exists():
            wrappers = fa.load_wrappers(release_dir / "WRAPPERS.json")
        if (release_dir / "roster.json").exists():
            roster_json = json.loads((release_dir / "roster.json").read_text())
    if plan is None and (launch_dir / "plan.json").exists():
        plan = fa.load_plan(launch_dir / "plan.json")
    if active is None and pending is None:
        for name in ("owner_assignment.json", "failover/assignment_last_good.json"):
            path = launch_dir / name
            if path.exists():
                active, pending = fa.load_assignment_document(path)
                break
    if status is None and (launch_dir / "status.json").exists():
        try:
            status = json.loads((launch_dir / "status.json").read_text())
        except ValueError:
            status = None
    run_id, generation = assignment_identity(plan) if plan else ("", "")
    return fa.FleetInputs(
        wrappers=wrappers, plan=plan, roster_json=roster_json, active=active, pending=pending,
        receipts=fa.load_receipts(launch_dir), presence=fa.presence_from_status(status) if status else {},
        members=list(members or []), retired_composers=set(retired_composers or ()), heads=dict(heads or {}),
        run_id=run_id or str((wrappers or {}).get("run_id", "")), generation=generation or str((wrappers or {}).get("generation", "")),
        launch_id=str((plan or {}).get("launch_id", "")),
    )


def _diff(previous: dict | None, state: dict) -> dict:
    before = {int(n["node_id"]): n for n in (previous or {}).get("nodes", [])}
    changes = {}
    for entry in state["nodes"]:
        old = before.get(int(entry["node_id"]))
        if old is None:
            changes[str(entry["node_id"])] = {"from": None, "to": entry["role"], "slots": entry["checkpoint_slots"]}
        elif (old["role"], old["checkpoint_slots"], old["liveness"]) != (entry["role"], entry["checkpoint_slots"], entry["liveness"]):
            changes[str(entry["node_id"])] = {"from": old["role"], "to": entry["role"], "slots": entry["checkpoint_slots"],
                                              "liveness": [old["liveness"], entry["liveness"]]}
    for node in set(before) - {int(n["node_id"]) for n in state["nodes"]}:
        changes[str(node)] = {"from": before[node]["role"], "to": None}
    return changes


def write_back(launch_dir: Path, *, plan=None, active=None, pending=None, status=None, release_dir=None,
               render_dir=None, env=None, now=None, log=print, members=None, retired_composers=None, heads=None) -> dict:
    """Derive + persist fleet_state.json; render on a digest change. Never raises."""
    env = os.environ if env is None else env
    now = time.time() if now is None else float(now)
    launch_dir = Path(launch_dir)
    result = {"outcome": "disabled", "changed": False, "rendered": [], "blockers": [], "version": None, "digest": ""}
    if str(env.get("MESH_FLEET_ASSIGNMENT_WRITEBACK", "1")).strip() in ("0", "false", "False"):
        log("fleet_assignment_writeback=disabled", flush=True)
        return result
    try:
        release = resolve_release_dir(launch_dir, release_dir, env)
        out_dir = resolve_render_dir(launch_dir, release, render_dir, env)
        inputs = build_inputs(launch_dir, plan=plan, active=active, pending=pending, status=status, release_dir=release,
                              members=members, retired_composers=retired_composers, heads=heads)
        state = fa.compute_fleet_state(inputs)
        state_path = launch_dir / fa.STATE_DIR / fa.STATE_FILE
        previous = None
        if state_path.exists():
            try:
                previous = json.loads(state_path.read_text())
            except ValueError:
                previous = None
        stored, changed = fa.write_fleet_state(state_path, state, now=now)
        result.update(version=stored.get("version"), digest=stored.get("digest"), changed=changed, state=stored)
        if not changed and (out_dir / fa.MANIFEST_FILE).exists():
            result["outcome"] = "unchanged"
            log(f"fleet_assignment_writeback=unchanged version={stored.get('version')} digest={stored.get('digest')}", flush=True)
            return result
        rendered = fa.render_generation(stored, sealed_wrappers=inputs.wrappers, sealed_roster_json=inputs.roster_json)
        written = fa.write_render(out_dir, rendered)
        result.update(outcome="changed", rendered=written, blockers=rendered["blockers"], render_dir=str(out_dir))
        with (launch_dir / fa.STATE_DIR / "transitions.jsonl").open("a") as out:
            out.write(json.dumps({"at": now, "version": stored.get("version"), "digest": stored.get("digest"),
                                  "active_revision": stored["assignment"]["active_revision"],
                                  "changes": _diff(previous, stored), "rendered": written,
                                  "blockers": [b["code"] for b in rendered["blockers"]]}, sort_keys=True) + "\n")
        log(f"fleet_assignment_writeback=changed version={stored.get('version')} digest={stored.get('digest')} "
            f"render_dir={out_dir} files={len(written)} blockers={len(rendered['blockers'])}", flush=True)
        for blocker in rendered["blockers"]:
            log(f"fleet_assignment_render_blocker code={blocker['code']} detail={json.dumps(blocker.get('detail', ''))[:200]}", flush=True)
        return result
    except Exception as exc:  # noqa: BLE001 - the coordinator loop must never die of a write-back
        result.update(outcome="error", error=repr(exc)[:300])
        log(f"fleet_assignment_writeback=error detail={repr(exc)[:300]}", flush=True)
        return result


def after_tick(supervisor, status, *, env=None, log=None) -> dict:
    """The one-line coordinator hook (see the module docstring)."""
    log = log or getattr(supervisor, "log", print)
    active = pending = None
    last_good = getattr(supervisor, "last_good", None) or {}
    try:
        if last_good.get("active"):
            active = OwnerAssignment.from_json_dict(last_good["active"])
        if last_good.get("pending"):
            pending = OwnerAssignment.from_json_dict(last_good["pending"])
    except Exception as exc:  # noqa: BLE001
        log(f"fleet_assignment_writeback=error detail=last_good_unparseable:{repr(exc)[:160]}", flush=True)
        return {"outcome": "error", "error": repr(exc)[:160]}
    clock = getattr(supervisor, "clock", time)
    return write_back(Path(getattr(supervisor, "output")), plan=getattr(supervisor, "plan", None), active=active,
                      pending=pending, status=status, env=env, now=clock.time(), log=log)
