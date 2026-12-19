"""A real learner's expert lane at its own pace (EXPERT_AGG_DESIGN.md section 3.1: "a learner never
waits for a publish").

Without this the real learner's expert client (``legacy_expert_binding.SparkLegacyExpertAdapter``)
moves only when the training step calls ``after_optimizer_step``: a captured row is handed to the
sender one step after its capture, the sender's result is read one step later still, a relay that
went away is dialled again from the training thread, and nothing happens between two steps.  A
step of a real learner at launch shape took 34 to 37 s.

With the sealed key ``MESH_EVL_LEARNER_EXPERT_PACE_S`` in the expert profile's environment map
(read only under sealed owner hosting; absent: nothing here is constructed):

* a thread of the adapter's own runs every ``pace`` seconds.  It moves prepared rows to the
  sender and reads the sender's results (the controller's two queue phases, which the kit already
  ran beside a training step in its overlapped poll), dials a lost relay again, and, when the
  version blobs are sealed (``MESH_EVL_SWARM``) with the seeds' addresses, asks a seed which blobs
  take the learner's versions forward, fetches them FROM THE SEED over connections it opens itself
  and hands every frame to the kit's own install path (``BackboneExpertMesh._evl_install``: the
  receiver stages it).  A learner is push only: it listens on no port and connects to no learner;
* the training step's part is what must happen between two steps and nothing else: capture of
  the adapters (a copy) and installation of versions that have arrived.  It takes the lane's lock
  WITHOUT waiting: when the lane's thread is inside its short queue phase the step skips its part
  and does it at the next boundary.  It dials nothing and waits for nothing;
* every expert that is due is captured at a step boundary: the kit's owner-phase walk (an expert is
  captured only at steps whose number equals its id modulo the ownership modulus) is not applied,
  because for a learner that owns nothing the modulus is its own composer id plus one;
* the queues are the kit's and are bounded as before: one captured row per expert until the
  owner's next version of that expert is installed or the row's own deadline passes (so a newer
  capture never queues behind an unsent older one for the same expert), a ceiling on such experts,
  the sender's item and byte limits.

Where trusted owner hosts are sealed (the only place this lane exists) a version is installed only
with the slot holder's signed statement of it, verified under a validator-signed owner host map.  A
seed is not trusted for who wrote something: its index entry carries the statement and names the
maps, and this lane hands both to the kit's client the way the relay's answer does
(``_evl_take_special_item``), which verifies the map against the sealed validator quorum and the
statement against the frame actually received, inside ``_evl_install``.  Nothing is decided here.
A frame the receiver refuses (no statement, a statement that does not verify, anything else) is a
FAILED peer round: three in a row and the relay's own call, which carries the statements itself,
takes over.  A version the receiver refused is asked about every round and keeps the round failed
until the learner holds it, so rounds that happen not to ask about it cannot switch the relay's
call off again.

A version is installed only by the training thread at a step boundary (``_activate_ready_state``
inside the controller's poll, under the backend's safe point), never by the lane's thread: the
lane's thread only stages frames in the receiver, which the relay client's own sync thread has
always done.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

SEALED_PACE = "MESH_EVL_LEARNER_EXPERT_PACE_S"
# The seeds' addresses (host:port), comma separated, several to a value: ..._0, ..._1, ...  They are
# sealed beside the relays' own addresses; a learner takes them from the run object and from nowhere else.
SEALED_SEED_ADDRS = "MESH_EVL_SWARM_SEED_ADDRS_"
_PACE_MIN_S, _PACE_MAX_S = 0.05, 3600.0


class ExpertLaneError(ValueError):
    pass


def sealed_pace(env: Mapping[str, Any] | None) -> float | None:
    """The sealed pace in seconds; None when the key is absent."""
    raw = str((env or {}).get(SEALED_PACE, "") or "").strip()
    if not raw:
        return None
    try:
        pace = float(raw)
    except ValueError:
        raise ExpertLaneError(f"{SEALED_PACE} must be a number of seconds") from None
    if not _PACE_MIN_S <= pace <= _PACE_MAX_S:
        raise ExpertLaneError(f"{SEALED_PACE} must be between {_PACE_MIN_S} and {_PACE_MAX_S} seconds")
    return pace


def sealed_seed_addrs(env: Mapping[str, Any] | None) -> list[str]:
    """The seeds' addresses the profile seals, in the order of their keys."""
    env = env or {}
    names = sorted((str(k) for k in env if str(k).startswith(SEALED_SEED_ADDRS)), key=lambda k: (len(k), k))
    out: list[str] = []
    for name in names:
        for item in str(env[name]).split(","):
            item = item.strip()
            if not item:
                continue
            host, _, port = item.rpartition(":")
            if not host or not port.isdigit() or not 0 < int(port) < 65536:
                raise ExpertLaneError(f"{name}: {item!r} is not host:port")
            if item not in out:
                out.append(item)
    return out


def lane_for_adapter(adapter: Any) -> "LearnerExpertLane | None":
    """The lane of a learner's expert adapter when the run seals one, else None (and then nothing
    of this module runs)."""
    from mesh.runtime import expert_owner_hosts as _owner_hosts

    ro = getattr(adapter, "_run_object", None)
    if ro is None or _owner_hosts.owner_hosting_policy(ro) is None:
        return None
    env = (getattr(adapter, "expert_lane_config", None) or {}).get("env") or {}
    pace = sealed_pace(env)
    if pace is None:
        return None
    return LearnerExpertLane(adapter, pace, env=env)


class LearnerExpertLane:
    """The thread and the lock described in the module's text.  Built by ``lane_for_adapter``."""

    def __init__(self, adapter: Any, pace_s: float, *, env: Mapping[str, Any] | None = None) -> None:
        self.adapter = adapter
        self.pace_s = float(pace_s)
        self._env = dict(env or {})
        self._lock = threading.Lock()          # the controller's queue bookkeeping: step boundary or lane, never both
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._step = 0                          # the last step boundary the training thread reported
        self._identity: Any = None
        self.delta: Any = None                  # an ExpertDeltaClient when the peer transport is sealed with addresses
        self._peer_failures = 0
        self._peer_round_no = 0
        # Versions the receiver refused from a seed and the learner still does not hold: expert -> version.
        self._refused: dict[str, int] = {}
        # Owner host maps a seed gave that the client did not take (not a map of this run): not fetched
        # again (bounded; a wrong map can only cost the frame, which the relay's call then brings).
        self._maps_not_taken: dict[str, None] = {}
        # The kit captures an expert only at steps of its owner's phase: step % modulus == expert %
        # modulus, and the modulus of a learner that owns nothing is its own composer id plus one (an
        # admitted learner's id is 16,384 or more): one row per expert in sixteen thousand steps.  The
        # walk exists to line up the rounds of owners that are learners; under trusted owner hosts a
        # window decides what is folded together, so under this lane every due expert is captured.
        adapter.controller._capture_owner_phase_off = True
        self.stats: dict[str, Any] = {
            "pace_s": self.pace_s, "ticks": 0, "tick_errors": 0, "tick_ms_max": 0.0, "lock_ms_max": 0.0,
            "boundaries": 0, "boundaries_skipped_lane_busy": 0, "boundary_ms_max": 0.0,
            "reconnects": 0, "rows_handed_to_sender_between_steps": 0,
            "peer_rounds": 0, "peer_rounds_failed": 0, "peer_frames": 0, "peer_frames_staged": 0,
            "peer_frames_refused_by_the_receiver": 0, "peer_rounds_failed_by_a_refusal": 0,
            "peer_statements_handed_over": 0, "peer_statements_already_held": 0,
            "peer_frames_without_a_statement": 0,
            "peer_owner_maps_fetched": 0, "peer_owner_maps_not_taken": 0,
            "peer_frame_bytes": 0, "relay_pull_resumed": 0, "last_error": "",
        }

    # -- the training thread ------------------------------------------------------------------
    def training_step(self, step: int) -> dict[str, Any]:
        """The step boundary.  Never waits: for the lane's thread, for a relay, for a publish."""
        t0 = time.perf_counter()
        self._step = max(self._step, int(step))
        if not self._lock.acquire(blocking=False):
            self.stats["boundaries_skipped_lane_busy"] += 1
            a = self.adapter
            return {
                "step": int(step), "poll": None, "degraded": bool(a.degraded), "lane_busy": True,
                "refreshed_experts": [], "owned_expert_folds": a.owned_expert_folds,
                "peer_expert_installs": a.peer_expert_installs,
            }
        try:
            out = self.adapter._step_boundary(int(step), reconnect=False)
        finally:
            self._lock.release()
        self.stats["boundaries"] += 1
        self.stats["boundary_ms_max"] = max(self.stats["boundary_ms_max"], round((time.perf_counter() - t0) * 1000.0, 3))
        return out

    # -- the lane's own thread ----------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._build_delta_client()
        self._thread = threading.Thread(target=self._loop, name=f"expert-lane-{getattr(self.adapter, 'composer_id', 0)}",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=max(5.0, 2.0 * self.pace_s))
        if self.delta is not None:
            try:
                self.delta.stop()
            except Exception:  # noqa: BLE001
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 - the lane never ends because one round failed
                self.stats["tick_errors"] += 1
                self.stats["last_error"] = f"{type(exc).__name__}: {exc}"[:200]
            self._stop.wait(max(0.01, self.pace_s - (time.monotonic() - t0)))

    def tick(self) -> None:
        """One round of the lane (the thread's body; a test may call it directly)."""
        t0 = time.perf_counter()
        a = self.adapter
        # 1. A relay that went away is dialled from here, not from the training thread.
        with a._lock:
            lost = a._started and not a._stopped and (a.degraded or not a._connected)
            if lost:
                a._failover_locked(start_idx=(a._active_idx + 1) % len(a.endpoints), attach_controller=True,
                                   reason="lane_reconnect", step=self._step)
                self.stats["reconnects"] += 1
        # 2. The controller's two queue phases: prepared rows to the sender, the sender's results back.
        #    Short, local, no network: the sender's own threads do the sending.
        ctl = a.controller
        step = int(self._step)
        t_lock = time.perf_counter()
        with self._lock:
            before = self._sender_backlog(ctl)
            # Under owner hosting a learner folds nothing, so the kit's rule that a row captured at a step
            # is handed over at the next one (it keeps two OWNERS' folds alike) has nothing to protect here.
            ctl._poll_guard("lane_evidence_prepare", lambda: ctl._poll_evidence_prepare(step, allow_current_step=True))
            handed = max(0, self._sender_backlog(ctl) - before)
            ctl._poll_guard("lane_evidence_publisher", lambda: ctl._poll_evidence_publisher(step))
        self.stats["rows_handed_to_sender_between_steps"] += handed
        self.stats["lock_ms_max"] = max(self.stats["lock_ms_max"], round((time.perf_counter() - t_lock) * 1000.0, 3))
        # 3. Versions from peers (network; outside the lock).
        if self.delta is not None:
            self._peer_round()
        self.stats["ticks"] += 1
        self.stats["tick_ms_max"] = max(self.stats["tick_ms_max"], round((time.perf_counter() - t0) * 1000.0, 3))

    @staticmethod
    def _sender_backlog(ctl: Any) -> int:
        try:
            return int(ctl.evidence_publisher.backlog_artifacts)
        except Exception:  # noqa: BLE001
            return 0

    # -- versions from peers ------------------------------------------------------------------
    def _build_delta_client(self) -> None:
        """A client of the sealed seeds and of nothing else: it opens connections to them, binds no
        listening socket and never connects to another learner (mesh/runtime/expert_seed_client.py)."""
        from mesh.runtime import expert_delta_seed as _eds
        from mesh.runtime import expert_seed_client as _esc

        policy = _eds.sealed_expert_swarm(self._env)
        seeds = sealed_seed_addrs(self._env)
        if policy is None or not seeds:
            return
        a = self.adapter
        rt0 = a._coordinator.runtimes[0]
        numel = int(rt0.state.t_up[0].numel() + rt0.state.t_dn[0].numel())
        identity = None
        if int(getattr(policy.cfg, "auth", 0) or 0):
            # Sealed authentication: every request is signed with the learner's own admitted key.
            from mesh.runtime.trunk_syncer import swarm as _swarm

            seed = getattr(a, "_learner_seed", None)
            if seed is None:
                raise ExpertLaneError("the transport seals authentication: the learner's key is needed")
            identity = _swarm.SwarmIdentity(run_id=str(a._run_id), seed=bytes(seed),
                                            participant_id=str(getattr(a, "_learner_participant_id", "") or ""),
                                            incarnation=int(getattr(a, "_learner_incarnation", 1) or 1))
        self._identity = identity
        self.delta = _esc.ExpertSeedClient(policy, seeds, run_id=str(a._run_id), numel=numel,
                                           node_id=int(a.composer_id), identity=identity)

    def _wanted(self) -> dict[str, int]:
        """The versions held of the experts this learner routes to (all of them when routed sync is off)."""
        from mesh.runtime.async_expert_state import ExpertStateKey

        a = self.adapter
        held: dict[str, int] = {}
        for rt in a._coordinator.runtimes:
            for eid in range(int(rt.n_experts)):
                held[ExpertStateKey(int(rt.layer_ordinal), int(eid)).wire_key] = int(rt.base_versions[eid])
        # The receiver's own view, as the relay client's sync uses it: the newest version of each expert
        # it holds OR has staged for the next step boundary.  A frame already staged is not fetched again
        # and the next delta is asked for on top of it.
        receiver = getattr(a.controller, "state_receiver", None)
        view = getattr(receiver, "sync_view", None)
        if callable(view):
            try:
                for wire_key, version, _checksum in view()[1]:
                    if str(wire_key) in held:
                        held[str(wire_key)] = max(held[str(wire_key)], int(version))
            except Exception:  # noqa: BLE001 - the installed versions are a correct, slower question
                pass
        # A version the receiver refused is settled once the learner holds it (the relay brought it).
        for wk in [wk for wk, v in self._refused.items() if int(held.get(wk, -1)) >= int(v)]:
            self._refused.pop(wk, None)
        # The experts the learner routes most to are asked about every round, every expert it holds
        # every sixth round (the learner's bank holds all of them and its forward pass may use any).
        # An expert with a refused version is asked about every round until that is settled.
        routed = getattr(getattr(a, "mesh", None), "_evl_routed_keys", None)
        self._peer_round_no += 1
        if routed and self._peer_round_no % 6:
            held = {wk: v for wk, v in held.items() if wk in routed or wk in self._refused}
        return held

    def _peer_round(self) -> None:
        a = self.adapter
        mesh = a.mesh
        if mesh is None:
            return
        self.stats["peer_rounds"] += 1
        have = self._wanted()
        paths = self.delta.ask(have)
        if paths is None:
            self._peer_failed(mesh)
            return
        failed = False
        for wk in [wk for wk in self._refused if wk in have and not paths.get(wk)]:
            self._refused.pop(wk, None)     # the seeds offer nothing newer than what is held: nothing is owed
        for wk in sorted(paths):
            for entry in paths[wk]:
                frame = self.delta.frame(entry)
                if frame is None:
                    failed = True
                    break
                self.stats["peer_frames"] += 1
                self.stats["peer_frame_bytes"] += len(frame)
                self._hand_over_statement(mesh, entry, frame)
                new_version = self._install_frame(mesh, frame, have)
                if new_version is None:
                    self.stats["peer_frames_refused_by_the_receiver"] += 1
                    self._note_refused(wk, frame)
                    break
                self.stats["peer_frames_staged"] += 1
                if int(self._refused.get(wk, -1)) <= int(new_version):
                    self._refused.pop(wk, None)
        if self._refused and not failed:
            # A frame the receiver refused is a round that delivered nothing usable, exactly as a round
            # without an answer: it takes the same road to the relay's own call.  It stays so until the
            # learner holds that version, whatever this round happened to ask about.
            self.stats["peer_rounds_failed_by_a_refusal"] += 1
            failed = True
        if failed:
            self._peer_failed(mesh)
            return
        self._peer_failures = 0
        # While the seeds answer and deliver, the relay's own call is not made.
        mesh.evl_pull_disabled = True

    def _note_refused(self, wk: str, frame: bytes) -> None:
        from mesh.runtime.async_expert_state import ExpertStateArtifact

        try:
            version = int(ExpertStateArtifact.from_bytes(frame).manifest.new_version)
        except Exception:  # noqa: BLE001 - the install path refused it; the version it claimed is unknown
            version = 1 << 62
        self._refused[str(wk)] = max(int(self._refused.get(str(wk), -1)), version)

    def _hand_over_statement(self, mesh: Any, entry: Mapping[str, Any], frame: bytes) -> None:
        """What a seed's entry carries beside the frame goes to the kit's client the way the relay's
        answer hands it over: the owner host maps the entry names that the client does not hold yet
        (fetched from a seed by their sha-256 id; the client verifies the sealed validator quorum and
        takes or drops them) and the slot holder's statement (kept by the client under the frame's own
        expert, version and checksum, and verified at install against the frame's manifest).  This
        lane verifies nothing and installs nothing because of what a seed said."""
        from mesh.runtime import expert_delta_seed as _eds
        from mesh.runtime.async_expert_state import ExpertStateArtifact
        from mesh.runtime.backbone import evl_writer_statements as _EWS

        take = getattr(mesh, "_evl_take_special_item", None)
        if not callable(take):
            return
        statement = _eds.statement_of_entry(entry)
        if not statement:
            self.stats["peer_frames_without_a_statement"] += 1
            return
        try:
            m = ExpertStateArtifact.from_bytes(frame).manifest
        except Exception:  # noqa: BLE001 - the install path refuses such a frame itself
            return
        fetch = getattr(self.delta, "owner_map", None)
        for sha in _eds.owner_maps_of_entry(entry):
            if sha in (getattr(mesh, "_owner_host_maps", None) or {}) or sha in self._maps_not_taken or not callable(fetch):
                continue
            raw = fetch(sha)
            if raw is None:
                continue                # no seed gave it now: the frame is refused if it was needed, and asked again
            self.stats["peer_owner_maps_fetched"] += 1
            take(SimpleNamespace(kind=_EWS.KIND_OWNER_MAP, wire_key="", new_version=0, new_checksum=sha, payload=raw))
            if sha not in (getattr(mesh, "_owner_host_maps", None) or {}):
                self.stats["peer_owner_maps_not_taken"] += 1
                self._maps_not_taken[sha] = None
                while len(self._maps_not_taken) > 64:
                    self._maps_not_taken.pop(next(iter(self._maps_not_taken)))
        key = (str(m.key.wire_key), int(m.new_version), str(m.new_checksum))
        if key in (getattr(mesh, "_evl_writer_stmts", None) or {}):
            # The client already keeps a statement of exactly this version (its relay's, or an earlier
            # entry's): a seed's never replaces it.  The relay's own answer always replaces a kept one.
            self.stats["peer_statements_already_held"] += 1
            return
        take(SimpleNamespace(kind=_EWS.KIND_STATEMENT, wire_key=key[0], new_version=key[1], new_checksum=key[2],
                             payload=statement))
        self.stats["peer_statements_handed_over"] += 1

    def _peer_failed(self, mesh: Any) -> None:
        self.stats["peer_rounds_failed"] += 1
        self._peer_failures += 1
        if self._peer_failures >= 3 and getattr(mesh, "evl_pull_disabled", False):
            # The last resort: the relay's own call takes over until a peer round works again.
            mesh.evl_pull_disabled = False
            self.stats["relay_pull_resumed"] += 1

    @staticmethod
    def _install_frame(mesh: Any, frame: bytes, have: Mapping[str, int]) -> int | None:
        """One published frame through the kit's install path; the version it leads to, or None when
        the receiver refused it."""
        from mesh.runtime.async_expert_state import ExpertStateArtifact

        m = ExpertStateArtifact.from_bytes(frame).manifest
        item = SimpleNamespace(wire_key=m.key.wire_key, kind=m.kind, base_version=int(m.base_version),
                               new_version=int(m.new_version), new_checksum=str(m.new_checksum), nbytes=len(frame),
                               cid="")
        ok = mesh._evl_install(frame, item, dict(have))
        if ok or bool(getattr(mesh, "_evl_last_install_benign", False)):
            return int(m.new_version)
        return None

    def summary(self) -> dict[str, Any]:
        out = dict(self.stats)
        if self.delta is not None:
            out["peer"] = dict(self.delta.stats)
        return out


def seal_seed_addrs(addrs: Sequence[str]) -> dict[str, str]:
    """The sealed values that carry the seeds' addresses (a value holds at most 256 characters)."""
    out: dict[str, str] = {}
    cur: list[str] = []
    for addr in [str(a) for a in addrs]:
        if cur and len(",".join(cur + [addr])) > 250:
            out[f"{SEALED_SEED_ADDRS}{len(out)}"] = ",".join(cur)
            cur = []
        cur.append(addr)
    if cur:
        out[f"{SEALED_SEED_ADDRS}{len(out)}"] = ",".join(cur)
    return out
