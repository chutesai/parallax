"""Trainer glue for the pack-free / pack-primed join (MESH_JOIN_ANY_STEP=1).

Kept out of scripts/experiment_local_parallax_c_sweep.py: the script only
decides WHEN (after the trunk wiring is built and started, after the
join-aware start-line warmup validation, before the first step) and passes
its live objects here. Everything is testable with fakes
(tests/runtime/test_join_hydration.py, tests/runtime/test_join_gating.py,
tests/runtime/test_pack_producer.py).

Sequence on a joiner (every local rank runs it; the leader = the rank that
owns the TrunkLearner does the pulls, the followers join the fan-out):
  0. Entry guard (before torch): ``join_member_for_entry`` reads the host
     row the coordinator delivered (``join_host.json``) and the trainer
     validates its environment against that row's SEALED env -- never
     against itself (Review #4). An absent row refuses: register the host
     with ops/fleet/join_node.py and wait one coordinator tick.
  1. ``build_join_gate`` + ``JoinGate.install_holds`` BEFORE any pull: the
     trunk learner's offer hold, the async controller's evidence hold and
     the tree planes' observer mode are in place, so nothing can leave the
     box while the state is ``hydrating`` / ``quarantine``
     (mesh/runtime/join_gating.py).
  2. Sources: with MESH_JOIN_PACK_URL set the published join pack
     (mesh/runtime/pack_producer.py) is fetched, validated (run,
     generation, age, layout digest, completeness) and wrapped as the
     PRIMARY absolute / frame source (``PackTrunkTransport``,
     ``PackKeyframeHeadSource``); the relay frontier answers everything
     the pack does not match. Unset = pack-free (relay only). A pack that
     fails validation is refused loudly; MESH_JOIN_PACK_FALLBACK=1 lets
     the join continue relay-only instead (reported, never silent).
  3. ``run_join_hydration`` on the leader: trunk to completion (installs
     STAGED, not swapped), expert keyframe stream started in the background
     through the async controller's ``receive_state``.
  3b. Follower ranks never block in an NCCL collective while the leader
     hydrates (D5, b129: a cold leader's pull outlived the 2400 s NCCL PG
     watchdog on the waiting ranks). The leader broadcasts a nonce BEFORE
     pulling; followers wait on the file barrier
     ``<MESH_START_LINE_DIR>/join_barrier.<nonce>.json`` (progress lines every
     MESH_JOIN_PROGRESS_S x 6) that the leader writes once its lane is in --
     ``{"state": "done"}`` or ``{"state": "failed", ...}`` (followers raise) --
     and only then enter the collective below. MESH_JOIN_FOLLOWER_WAIT_S
     (default 0 = unbounded; torchrun reaps followers if the leader dies)
     bounds the wait.
  4. ``wiring.model_safe_boundary(start_step)`` on EVERY rank: the leader
     swaps the staged installs (EF := 0, optimizer slices reset, re-warm)
     and the node fan-out broadcasts the installed fragments to the
     followers; then ``wiring.end_of_hooks`` / ``end_of_step`` at the join
     step run the install-survival gate's EXACT checks (P2/P3) on the
     hydrate install in every alias on every rank -- the live tensors hold
     the publication before the first forward pass.
  5. The state moves to ``quarantine``; the script runs the two counted
     warmup steps, then ``join_admission.wait_after_join_warmup`` presents
     the join receipt (the heartbeat carries ``admission``).
  6. Every step at the model-safe boundary the script calls
     ``JoinGate.on_step``: the leader evaluates per-lane coverage, the
     verdict is broadcast, and on ``admit`` quarantine-time progress is
     discarded before contributions start.

Env: see mesh/runtime/join_hydration.py (hydration knobs),
mesh/runtime/join_gating.py (coverage knobs), mesh/runtime/pack_producer.py
(MESH_JOIN_PACK_URL, MESH_JOIN_PACK_CACHE, MESH_JOIN_PACK_MAX_AGE_S,
MESH_JOIN_PACK_MAX_MBPS) and mesh/runtime/join_admission.py
(MESH_JOIN_ANY_STEP, MESH_JOIN_FLEET_STEP). MESH_JOIN_PACK_FALLBACK (0):
1 = a refused pack degrades to the relay-only join instead of failing.
"""
from __future__ import annotations

from mesh.runtime.join_dynamic import attach_joined_learner, boot_joiner  # noqa: F401

import os
from pathlib import Path
from typing import Mapping

import json
import secrets
import time

from mesh.runtime.join_admission import load_join_host, validate_join_host
from mesh.runtime.join_gating import (
    CoverageConfig,
    JoinAdmissionState,
    JoinGate,
    RampAnchor,
    distributed_broadcast,
    installed_probe,
    pending_probe,
)
from mesh.runtime.join_hydration import (
    GrpcKeyframeHeadSource,
    JoinHydrationConfig,
    JoinHydrationError,
    run_join_hydration,
)


def join_member_for_entry(directory, *, node: int, ranks: int, plan) -> dict:
    """The ``member`` record ``validate_environment`` checks a joiner against:
    the coordinator-delivered host row's sealed env (fail closed on absence
    or a foreign row)."""
    from mesh.runtime.join_legacy import require_legacy
    require_legacy()
    from mesh.runtime.source_amendment import Ledger
    ledger = Ledger.load_delivered(directory, plan)   # a broken ledger raises: nothing is authorized silently
    row = validate_join_host(plan, load_join_host(directory, node=node, ranks=ranks), amendments=ledger)
    return {"required_env": dict(row.get("required_env", {})), "role": row.get("role", "learner"), "node": int(node),
            "amendments": ledger}


def expert_wire_keys(coordinator) -> list[str]:
    """``moe{ordinal}.expert{id}`` for every routed expert, exactly the
    enumeration PackGeometry.wire_keys() uses (ordinal = runtime index)."""
    runtimes = list(getattr(coordinator, "runtimes", ()) or ())
    if not runtimes:
        return []
    n_experts = int(getattr(runtimes[0], "n_experts"))
    return [f"moe{ordinal}.expert{expert}" for ordinal in range(len(runtimes)) for expert in range(n_experts)]


def keyframe_head_source(connection, env: Mapping[str, str] | None = None, *, log=print, cfg=None):
    """The relay head-store source: MESH_JOIN_KEYFRAME_RELAY, else the
    state-plane home (MESH_EVL_RELAY), else the connection's own endpoint.
    None when nothing is configured/reachable (reported, never silent)."""
    env = os.environ if env is None else env
    endpoint = (str(env.get("MESH_JOIN_KEYFRAME_RELAY", "") or "").strip()
                or str(env.get("MESH_EVL_RELAY", "") or "").strip()
                or str(getattr(connection, "endpoint", "") or "").strip())
    run_id = str(getattr(connection, "run_id", "") or env.get("MESH_FEDERATED_RELORA_RUN_ID", "") or "")
    if not endpoint or not run_id:
        log("join_hydration=" + '{"lane": "experts", "error": "no keyframe relay endpoint or run id"}', flush=True)
        return None
    try:
        if cfg is None:
            return GrpcKeyframeHeadSource.from_endpoint(endpoint, run_id=run_id)
        return GrpcKeyframeHeadSource.from_endpoint(endpoint, run_id=run_id,
                                                    min_rate_bytes_per_s=cfg.min_rate_bytes_per_s,
                                                    safety=cfg.ceiling_safety)
    except Exception as exc:  # noqa: BLE001 - reported; the caller decides (MESH_JOIN_REQUIRE_EXPERT_HEADS)
        log(f'join_hydration={{"lane": "experts", "error": "dial {endpoint}: {type(exc).__name__}: {exc}"}}', flush=True)
        return None


def expert_stage_entry(async_controller):
    """The consumer's intake for a fetched keyframe frame: the async
    controller's ``receive_state`` (identity + drain checks, then the
    receiver's locked ``stage``); the bare receiver only as a fallback for
    harness controllers without it. None when neither exists."""
    entry = getattr(async_controller, "receive_state", None)
    if callable(entry):
        return entry
    receiver = getattr(async_controller, "state_receiver", None)
    stage = getattr(receiver, "stage", None)
    return stage if callable(stage) else None


def expert_receiver(async_controller):
    """The receiver whose active versions / checksums the coverage gate
    reads (None for harness controllers without one)."""
    if async_controller is None:
        return None
    return getattr(async_controller, "state_receiver", None)


def learner_layouts(learner) -> dict[int, object]:
    return {int(p): learner.layout(int(p)) for p in learner.fragment_ids}


def pack_sources(*, learner, live_transport, live_head_source, wire_keys, run_id: str, generation: str,
                 env: Mapping[str, str] | None = None, log=print, fetch=None, now=None):
    """MESH_JOIN_PACK_URL -> (transport, head source, PackJoinPlan | None).
    Unset = the live sources unchanged. A refused pack raises
    JoinHydrationError unless MESH_JOIN_PACK_FALLBACK=1."""
    env = os.environ if env is None else env
    url = str(env.get("MESH_JOIN_PACK_URL", "") or "").strip()
    if not url:
        return live_transport, live_head_source, None
    from mesh.runtime import pack_producer as pp

    cache = Path(str(env.get("MESH_JOIN_PACK_CACHE", "") or "") or (Path.cwd() / "join_pack_cache"))
    kwargs = dict(run_id=run_id, generation=generation, cache_dir=cache, layouts=learner_layouts(learner),
                  wire_keys=list(wire_keys), model_config_sha256=str(env.get("MESH_PACK_MODEL_CONFIG_SHA256", "") or "") or None,
                  max_age_s=float(env.get("MESH_JOIN_PACK_MAX_AGE_S", "") or env.get("MESH_PACK_MAX_AGE_S", "") or 1800.0),
                  max_bytes_per_s=float(env.get("MESH_JOIN_PACK_MAX_MBPS", "") or 0.0) * 1e6 / 8.0, log=log)
    if fetch is not None:
        kwargs["fetch"] = fetch
    if now is not None:
        kwargs["now"] = now
    try:
        plan = pp.prepare_pack_join(url, **kwargs)
    except pp.PackError as exc:
        log(f'join_pack={{"phase": "refused", "url": "{url}", "reason": "{type(exc).__name__}: {str(exc)[:160]}"}}', flush=True)
        if str(env.get("MESH_JOIN_PACK_FALLBACK", "0")).strip() == "1":
            return live_transport, live_head_source, None
        raise JoinHydrationError(f"join pack refused: {exc}") from exc
    transport = pp.PackTrunkTransport(live_transport, plan.pack) if live_transport is not None else None
    head_source = pp.PackKeyframeHeadSource(live_head_source, plan.pack) if live_head_source is not None else None
    return transport, head_source, plan


def build_join_gate(*, wiring, learner, controller, planes, indexer_collector, fleet_step: int, ramp: RampAnchor | None,
                    rank: int, world_size: int, group=None, device=None, env: Mapping[str, str] | None = None,
                    log=print, state: JoinAdmissionState | None = None) -> JoinGate:
    """The per-process gate with its holds NOT yet installed (call
    ``install_holds`` before any pull). Probes are attached by
    ``run_trainer_join_hydration`` once the sources exist."""
    env = os.environ if env is None else env
    from mesh.runtime.join_legacy import require_legacy
    require_legacy(env)
    broadcast = distributed_broadcast(group, device, int(rank), int(world_size)) if world_size and int(world_size) > 1 else None
    survival = getattr(wiring, "survival", None) if wiring is not None else None
    gate = JoinGate(
        state=state or JoinAdmissionState(), cfg=CoverageConfig.from_env(env),
        hydration_cfg=JoinHydrationConfig.from_env(int(fleet_step), env), fleet_step=int(fleet_step),
        learner=learner, wiring=wiring, controller=controller, planes=list(planes or ()),
        indexer_collector=indexer_collector, survival_gate=survival, ramp=ramp, broadcast=broadcast,
        is_leader=learner is not None, log=log,
    )
    gate.barrier_env = env
    return gate


def _barrier_path(env, nonce: int) -> Path:
    directory = str(env.get("MESH_START_LINE_DIR", "") or "").strip()
    if not directory:
        import tempfile
        directory = tempfile.gettempdir()
    return Path(directory) / f"join_barrier.{int(nonce):016x}.json"


def leader_barrier_nonce(gate: JoinGate, *, world_size: int, rank: int) -> int | None:
    """One int64 from rank 0 to every local rank BEFORE the pull (a collective
    that completes at once: every rank is here). None on a single-rank box."""
    if int(world_size) <= 1:
        return None
    nonce = secrets.randbits(62) if int(rank) == 0 else 0
    return int(gate.broadcast(nonce))


def write_barrier(env, nonce, state: str, *, error: str = "") -> None:
    """``done`` must land (Review r2: a swallowed write left followers waiting while the leader entered
    the collective) -- its failure is fatal to the leader, which takes the box down (torchrun); a
    ``failed`` marker is best effort (the leader is raising anyway)."""
    if nonce is None:
        return
    from mesh.runtime.start_line import atomic_json
    try:
        atomic_json(_barrier_path(env, nonce), {"state": str(state), "error": str(error)[:400], "at": time.time()})
    except OSError as exc:
        if state == "done":
            raise JoinHydrationError(f"join leader could not publish its barrier: {exc}") from exc


def wait_barrier(env, nonce, *, log=print, poll_s: float = 1.0, clock=time.monotonic, sleep=time.sleep) -> None:
    """Follower side of the file barrier (module docstring 3b)."""
    if nonce is None:
        return
    path = _barrier_path(env, nonce)
    started = clock()
    every = 6.0 * float(str(env.get("MESH_JOIN_PROGRESS_S", "") or "10"))
    bound = float(str(env.get("MESH_JOIN_FOLLOWER_WAIT_S", "") or "0"))
    # progress-based bound: the leader's pre-warmup presence (heartbeat-r<leader>.json, refreshed every 2 s
    # while it hydrates) going stale means the leader is gone or wedged -- never wait on it forever
    stall = float(str(env.get("MESH_JOIN_FOLLOWER_STALL_S", "") or "900"))
    leader = Path(str(env.get("MESH_START_LINE_DIR", "") or "")) / "heartbeat-r0.json"
    next_log = started + every
    while True:
        if path.exists():
            try:
                record = json.loads(path.read_text())
            except (OSError, ValueError):
                record = None
            if isinstance(record, dict):
                if record.get("state") == "done":
                    return
                raise JoinHydrationError("join leader failed its hydration: " + str(record.get("error", ""))[:300])
        now = clock()
        if stall > 0 and now - started > stall and str(env.get("MESH_START_LINE_DIR", "") or "").strip():
            try:
                beat = json.loads(leader.read_text())
                age = time.monotonic() - float(beat.get("heartbeat_monotonic", 0.0))
            except (OSError, ValueError, TypeError):
                age = float("inf")
            if age > stall:
                raise JoinHydrationError(f"join follower: the leader's presence is {age:.0f}s stale "
                                         f"(MESH_JOIN_FOLLOWER_STALL_S={stall:.0f}); leader gone or wedged")
        if bound > 0 and now - started > bound:
            raise JoinHydrationError(f"join follower waited {now - started:.0f}s for the leader's hydration "
                                     f"(MESH_JOIN_FOLLOWER_WAIT_S={bound:.0f})")
        if now >= next_log:
            log('join_hydration={"lane": "follower", "waiting_s": %.0f}' % (now - started), flush=True)
            next_log = now + every
        sleep(poll_s)


def run_trainer_join_hydration(*, wiring, connection, coordinator, async_controller, start_step: int,
                               log=print, env: Mapping[str, str] | None = None, gate: JoinGate | None = None,
                               planes=(), indexer_collector=None, ramp: RampAnchor | None = None, rank: int = 0,
                               world_size: int = 1, group=None, device=None):
    """Steps 1-5 of the module docstring. Returns ``(JoinHydrationResult |
    None, JoinGate)``; the result is None on follower ranks. Raises
    SystemExit on a contract violation, JoinHydrationError on a lane that
    did not finish or an install that did not survive its hooks."""
    env = os.environ if env is None else env
    from mesh.runtime.join_legacy import require_legacy
    require_legacy(env)
    if wiring is None or getattr(wiring, "mode", "") != "1":
        raise SystemExit("MESH_JOIN_ANY_STEP=1 needs the production trunk lane (MESH_TRUNK_SYNCER=1)")
    cfg = JoinHydrationConfig.from_env(int(start_step), env)
    learner = getattr(wiring, "learner", None)
    if gate is None:
        gate = build_join_gate(wiring=wiring, learner=learner, controller=async_controller, planes=planes,
                               indexer_collector=indexer_collector, fleet_step=int(start_step), ramp=ramp,
                               rank=rank, world_size=world_size, group=group, device=device, env=env, log=log)
    gate.install_holds()
    # pre-warmup presence: the coordinator sees a progressing cold join (never reaps it)
    from mesh.runtime.join_admission import start_join_progress_presence
    if str(env.get("MESH_START_LINE_DIR", "") or "").strip() and str(env.get("MESH_DATA_BOX_ID", "") or "").strip():
        start_join_progress_presence(env["MESH_START_LINE_DIR"], node=int(env["MESH_DATA_BOX_ID"]),
                                     rank=int(env.get("MESH_PHYSICAL_LOCAL_RANK", rank) or rank),
                                     admission_of=gate.phase)
    nonce = leader_barrier_nonce(gate, world_size=world_size, rank=rank)
    result = None
    if learner is None:
        wait_barrier(env, nonce, log=log)
    try:
        result = _leader_hydration(gate=gate, learner=learner, connection=connection, coordinator=coordinator,
                                   async_controller=async_controller, cfg=cfg, env=env, log=log)
    except BaseException as exc:
        if learner is not None:
            write_barrier(env, nonce, "failed", error=f"{type(exc).__name__}: {exc}")
        raise
    if learner is not None:
        write_barrier(env, nonce, "done")
    # Collective: the leader swaps + fans out, the followers receive; then
    # the install-survival EXACT checks on the hydrate install (P2 / P3 at
    # the join step: no optimizer step has run since the swap).
    wiring.model_safe_boundary(int(start_step))
    if hasattr(wiring, "end_of_hooks"):
        wiring.end_of_hooks(int(start_step))
    if hasattr(wiring, "end_of_step"):
        wiring.end_of_step(int(start_step))
    gate.enter_quarantine(int(start_step))
    return result, gate


def _leader_hydration(*, gate, learner, connection, coordinator, async_controller, cfg, env, log):
    result = None
    if learner is not None:
        source = None
        stage = None
        if async_controller is not None:
            stage = expert_stage_entry(async_controller)
            if stage is None:
                raise JoinHydrationError("async expert controller exposes neither receive_state nor a state receiver")
            source = keyframe_head_source(connection, env, log=log, cfg=cfg)
        elif cfg.require_expert_heads:
            raise JoinHydrationError("MESH_JOIN_REQUIRE_EXPERT_HEADS=1 but the async expert controller is off")
        keys = expert_wire_keys(coordinator) if coordinator is not None else []
        run_id = str(getattr(connection, "run_id", "") or env.get("MESH_FEDERATED_RELORA_RUN_ID", "") or "")
        generation = str(env.get("MESH_FLEET_GENERATION", "") or env.get("MESH_LIVE_GENERATION", "") or "")
        transport, source, pack_plan = pack_sources(
            learner=learner, live_transport=learner.transport, live_head_source=source, wire_keys=keys,
            run_id=run_id, generation=generation, env=env, log=log,
        )
        if transport is not learner.transport:
            learner.transport = transport
        result = run_join_hydration(learner=learner, source=source, wire_keys=keys, stage=stage or (lambda a: False),
                                    cfg=cfg, log=log, swap=False)
        # Token cadence is part of the hydration contract. A trunk-only join
        # cannot arm expert capture until an authoritative head supplies it.
        from mesh.runtime.fold_cadence import policy_state
        if coordinator is not None and policy_state(coordinator) is not None:
            # D5: wait as long as the expert lane itself is alive (its own stall timer and
            # size-derived ceiling bound it); once it finished, a short grace for the staged
            # policy to land -- never a fixed wall clock sized for a warm box.
            grace = cfg.progress_every_s * 3 + 30.0
            finished_at = None
            while not getattr(async_controller, "fold_policy_hydrated", False):
                if result.experts is None:
                    raise JoinHydrationError("expert fold policy missing from join hydration")
                if result.experts.done.is_set():
                    finished_at = finished_at if finished_at is not None else time.monotonic()
                    if time.monotonic() - finished_at >= grace:
                        raise JoinHydrationError("expert fold policy missing from join hydration "
                                                 f"(expert lane finished {grace:.0f}s ago without it)")
                time.sleep(0.1)
            coordinator.fold_policy_tokens = coordinator.fold_clock_tokens()
            coordinator.apply_fold_policy(cfg.fleet_step)
        # Attach the coverage probes now that the sources exist.
        gate.trunk_report = result.trunk
        gate.expert_hydration = result.experts
        gate.head_source = source
        gate.wire_keys = list(keys)
        gate.stage = stage
        receiver = expert_receiver(async_controller)
        if receiver is not None:
            gate.installed_of = installed_probe(receiver)
            gate.pending_of = pending_probe(receiver)
        gate.frontier = lambda p, _t=learner.transport: _t.head(int(p))
        gate.pack_plan = pack_plan
    return result
