"""The REAL learner's expert client inside a kit learner process (for proof runs on a CPU).

``mesh/sim/kit_expert_learner.py`` is the simulator's own expert client: it makes rows and installs
versions with code of its own.  This module puts the kit's real client in its place for the learner
processes a proof run names: the kit's native expert classes on the CPU (code banks for every expert
of the shape, adapters, the coordinator and bridge a native backend builds) attached through
``mesh.runtime.legacy_expert_binding.attach_legacy_expert_adapter``, the entry every native backend
uses.  Rows are captured, coded, signed and sent by that client; versions are pulled, checked and
installed by it; with the sealed pace its lane runs on a thread of its own
(``mesh/runtime/expert_learner_lane.py``).

What is NOT real here, and is said in every result that uses this module:
* the process, its admission and its session are the simulator's learner (the kit's session client);
* there is no model and no forward pass: a "training step" adds a small deterministic change to the
  adapter factors of the experts the learner routes to and counts tokens for them;
* the step length and the capture cadence are simulator settings (a real learner at launch shape
  took 34 to 37 s per step and its recipe captures an expert's row every 32 steps).

It also writes what the proof's independent check reads from every learner: the learner's own signed
record of each row before the row is sent, a line per delivery, and a summary file.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

_HOOK_LOCK = threading.Lock()


class RealExpertClient:
    def __init__(self, learner: Any) -> None:
        import torch

        from mesh.model.federated_relora import (
            FederatedReLoRAAdamW,
            FederatedReLoRAConfig,
            FederatedReLoRACoordinator,
            FederatedReLoRALayerRuntime,
        )
        from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
        from mesh.model.federated_relora_controller import FederatedReLoRAControllerConfig
        from mesh.model.moe_offload import OffloadedExpertState
        from mesh.runtime import expert_owner_hosts as OH
        from mesh.runtime.expert_owner_host import deterministic_genesis_codes, slot_shape
        from mesh.runtime.legacy_expert_binding import attach_legacy_expert_adapter
        from mesh.runtime.legacy_expert_profile import extract_sealed_expert_lane_config

        self.learner = learner
        ro = dict(learner._run_object)
        client = learner._learner_client
        ident = learner._identity
        pol = OH.owner_hosting_policy(ro)
        if pol is None:
            raise RuntimeError("the run does not seal trusted owner hosts")
        self.policy = pol
        self.slots = int(pol.owner_host_slots)
        shape = slot_shape(ro)
        self.shape = shape
        self.run_id = str(ro["run_id"])
        self.pid = str(learner.telemetry.participant_id)
        self.inc = int(learner.telemetry.incarnation)
        self.seed = bytes(ident.seed)
        base = client.composer_base
        self.cid = int(base() if callable(base) else base)
        if self.cid <= 0:
            raise RuntimeError("no session yet")
        env = (extract_sealed_expert_lane_config(ro) or {}).get("env") or {}
        n_layers, n_experts = shape["layers"], shape["experts"]
        inter, d_in, rank = shape["inter"], shape["d_in"], shape["rank"]
        # The adapter settings an owner slot folds with (mesh/runtime/expert_owner_host.py: build), and the
        # capture cadence in steps: the simulator's to choose (a real recipe: first at step 32, then every 32).
        self.fold_every = max(1, int(os.environ.get("MESH_SIM_REAL_EXPERT_CAPTURE_EVERY_STEPS", "2") or 2))
        cfg = FederatedReLoRAConfig(
            rank=rank,
            alpha=float(env.get("MESH_FEDERATED_RELORA_ALPHA", "4.0") or 4.0),
            merge_rule="fleet_average",
            merge_weighting=str(env.get("MESH_FEDERATED_RELORA_MERGE_WEIGHTING", "sqrt_assignment")),
            adapter_scaling=str(env.get("MESH_FEDERATED_RELORA_ADAPTER_SCALING", "rslora")),
            persistent_heads=True,
            factor_wire_format=str(pol.evidence_codec),
            factor_wire_semantics=str(pol.evidence_semantics),
            factor_wire_error_feedback=bool(getattr(pol, "evidence_error_feedback", False)),
            scale_policy="macro_ema",
            scale_update_every=8,
            scale_ema=0.9,
            fold_start_step=1,
            fold_every=self.fold_every,
            late_fold_every=0,
        )
        # Ownership epochs sealed: a native learner's host installs the run's opening block assignment
        # before it attaches the expert entry (mesh/runtime/fleet_native_export.py), and the entry then
        # applies the validators' epoch records to it.  The same record is installed here, as the
        # genesis export writes it for a run that seals no participant (every block FROZEN, term 1,
        # mesh/participant/backends/spark_native/export_genesis.py), so that this client holds the epoch
        # chain's block assignment while its experts are written by owner slots.
        from mesh.control.ownership_epoch import dynamic_ownership_epochs_enabled

        if dynamic_ownership_epochs_enabled(ro):
            from mesh.control import schema as _S
            from mesh.runtime.active_assignment import active_assignment, install_active_assignment
            from mesh.runtime.owner_assignment import BlockAssignment, BlockGeometry

            if not isinstance(active_assignment(), BlockAssignment):
                total_blocks = int((ro.get("geometry") or {}).get("B", 0) or 0)
                if total_blocks <= 0:
                    raise RuntimeError("ownership epochs are sealed and the run object names no block count")
                geometry = BlockGeometry(tuple(sorted(
                    ((l * n_experts + e) % total_blocks, l, e) for l in range(n_layers) for e in range(n_experts))), 1, 2)
                install_active_assignment(BlockAssignment.create(
                    binding=_S.binding_of(ro), revision=1, geometry=geometry,
                    own_rows=[dict(v=1, block=b, holder_pid="", holder_inc=0, term=1, state="FROZEN", replicas=[],
                                   reason="no-capacity") for b in range(total_blocks)],
                    # no composer: what a native learner of a run that seals no participant is handed
                    # (mesh/runtime/opening_provider.py, the zero-learner opening).  This client used to
                    # name itself here, which set the kit's ownership modulus to 1 and hid from every run
                    # of the simulator that a learner of the tier never reached an expert's capture phase.
                    composers={},
                ))
        self.runtimes = []
        self.banks = []
        for layer in range(n_layers):
            t_up = torch.zeros((n_experts, inter, d_in), dtype=torch.int8)
            t_dn = torch.zeros((n_experts, d_in, inter), dtype=torch.int8)
            for e in range(n_experts):
                # the first version the owner slots start from when the run seals no genesis bank
                t_up[e], t_dn[e] = deterministic_genesis_codes(layer, e, inter, d_in)
            bank = OffloadedExpertState(
                layer_key=f"moe{layer}", expert_ids=list(range(n_experts)), n_routed_experts=n_experts,
                t_up=t_up, t_dn=t_dn,
                a_up=torch.full((n_experts,), 0.125, dtype=torch.float32),
                a_dn=torch.full((n_experts,), 0.125, dtype=torch.float32),
                masters_up={}, masters_dn={}, train_wgrads=False, owned_lids=set(), need_step_buffers=False,
            )
            self.banks.append(bank)
            self.runtimes.append(FederatedReLoRALayerRuntime(
                state=bank, layer_ordinal=layer, composer_id=self.cid, world_size=self.cid + 1, config=cfg,
            ))
        coordinator = FederatedReLoRACoordinator(
            self.runtimes, FederatedReLoRAAdamW(self.runtimes, cfg), composer_id=self.cid, world_size=self.cid + 1,
        )
        bridge = FederatedReLoRAAsyncBridge(coordinator, run_id=self.run_id, membership_epoch=0)
        self.refreshed: list[tuple[int, int]] = []
        target = SimpleNamespace(coordinator=coordinator, bridge=bridge, optimized_recipe=True,
                                 refresh_synced=lambda r, e: self.refreshed.append((int(r), int(e))))
        target.bindings = target
        target.native = target
        self.target = target
        out_dir = None
        raw_dir = os.environ.get("MESH_SIM_KIT_EXPERT_OUT", "").strip()
        if raw_dir:
            out_dir = Path(raw_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = out_dir
        self._signed_fh = open(out_dir / f"{self.pid[:16]}.signed.jsonl", "a", encoding="utf-8") if out_dir else None
        self._record_fh = open(out_dir / f"{self.pid[:16]}.evidence.jsonl", "a", encoding="utf-8") if out_dir else None
        self._io_lock = threading.Lock()
        self.stats: dict[str, Any] = {
            "client": "real", "evidence_items": 0, "evidence_bytes": 0, "evidence_batches": 0, "deliver_errors": 0,
            "deliver_refused": {}, "last_accept_ts": 0.0, "sync_bytes": 0, "sync_calls": 0, "sync_items": 0,
            "versions_installed": 0, "boundaries": 0, "boundary_ms": [], "send_wait_s": [],
            "installs_per_step": [],
        }
        self.code_hashes: dict[str, dict[str, str]] = {}
        self.routed: set[tuple[int, int]] = set()
        self.step = 0
        self.step_s = max(0.0, float(os.environ.get("MESH_SIM_REAL_EXPERT_STEP_S", "0") or 0.0))
        # how far one synthetic step moves an adapter factor (the proof's check wants every fold to change a
        # parameter; a real learner's first rows are small and may change none)
        self.train_step = float(os.environ.get("MESH_SIM_REAL_EXPERT_TRAIN_STEP", "0.15") or 0.15)
        self.routed_only = os.environ.get("MESH_SIM_REAL_EXPERT_TRAIN_ROUTED_ONLY", "0") == "1"
        self._last_boundary = 0.0
        self._captured_at: dict[str, float] = {}
        _elc = ((ro.get("legacy_trunk_home") or {}).get("expert_lane_config") or {}) if isinstance(ro, dict) else {}
        self.adapter = attach_legacy_expert_adapter(
            target, run_object=ro, composer_id=self.cid, node_id=int(learner.telemetry.node_id),
            world_size=self.cid + 1,
            controller_config=FederatedReLoRAControllerConfig(
                evidence_bytes_per_step=64 << 20, state_bytes_per_step=64 << 20, activation_delay_steps=1,
                max_publish_workers=2,
                max_prepare_pending=int(_elc.get("max_prepare_pending", 2)),
            ),
            start=False,
            learner_proof_provider=client.proof, learner_seed=self.seed, learner_participant_id=self.pid,
            learner_incarnation=self.inc,
        )
        # The proof's check needs this learner's own signed record of every row, written before the row
        # leaves (a row can be stored by a relay whose answer never arrives).  An observer of the real
        # client's send, not a change of it.
        inner = self.adapter._send_with_failover

        def observed(method_name: str, *args: Any, **kwargs: Any) -> Any:
            if method_name != "send_evidence" or not args:
                return inner(method_name, *args, **kwargs)
            return self._observe_send(inner, method_name, args, kwargs)

        self.adapter._send_with_failover = observed
        self.adapter.start()

    # -- records for the independent check --------------------------------------------------------
    def _observe_send(self, inner: Any, method_name: str, args: tuple, kwargs: dict) -> Any:
        from nacl.signing import SigningKey

        from mesh.runtime.expert_fold_oracle import sign_evidence_submission

        art = args[0]
        m = art.manifest
        raw = art.to_bytes()
        wk = str(m.key.wire_key)
        if int(m.assignment_count) == 0:
            self.stats["rows_sent_with_zero_tokens"] = int(self.stats.get("rows_sent_with_zero_tokens", 0)) + 1
        with self._io_lock:
            if self._signed_fh is not None:
                rec = sign_evidence_submission(
                    signing_key=SigningKey(self.seed), run_id=self.run_id, round_idx=0,
                    layer=int(m.key.layer_index), expert=int(m.key.expert_id), composer_id=int(m.composer_id),
                    base_version=int(m.base_version), assignment_count=int(m.assignment_count),
                    codec=str(self.policy.evidence_codec), raw_wire_bytes=raw,
                )
                rec["participant_id"] = self.pid
                self._signed_fh.write(json.dumps(rec) + "\n")
                self._signed_fh.flush()
        ok, err = False, ""
        try:
            out = inner(method_name, *args, **kwargs)
            ok = True
            return out
        except Exception as exc:  # noqa: BLE001 - recorded, then the real client's own handling continues
            err = f"{type(exc).__name__}: {exc}"[:160]
            raise
        finally:
            with self._io_lock:
                st = self.stats
                if ok:
                    st["last_accept_ts"] = round(time.time(), 3)
                    st["evidence_items"] += 1
                    st["evidence_bytes"] += len(raw)
                    st["evidence_batches"] += 1
                    t_cap = self._captured_at.pop(wk, None)
                    if t_cap is not None:
                        st["send_wait_s"] = st["send_wait_s"][-255:] + [round(time.monotonic() - t_cap, 3)]
                else:
                    st["deliver_errors"] += 1
                    reason = err.split(":")[0] or "refused"
                    st["deliver_refused"][reason] = st["deliver_refused"].get(reason, 0) + 1
                if self._record_fh is not None:
                    self._record_fh.write(json.dumps({
                        "ts": round(time.time(), 3), "composer_id": int(m.composer_id), "participant_id": self.pid,
                        "wire_key": wk, "base_version": int(m.base_version), "slot": int(m.key.expert_id) % self.slots,
                        "evidence_id": str(m.idempotency_key), "delivery": str(m.idempotency_key),
                        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "accepted": ok, "error": err,
                    }) + "\n")
                    self._record_fh.flush()

    # -- one training step boundary ---------------------------------------------------------------
    def boundary(self) -> None:
        import torch

        now = time.monotonic()
        if self.step_s > 0 and self._last_boundary and now - self._last_boundary < self.step_s:
            return          # the "training step" is still running: the expert client is not called
        self._last_boundary = now
        self.step += 1
        t0 = time.perf_counter()
        # The step's training: the adapters of the routed experts move, their tokens are counted.
        gen = torch.Generator().manual_seed((self.cid * 1_000_003 + self.step) & 0x7FFFFFFF)
        # Every expert of the shape gets tokens in a step (at launch shape a step routes each token to 10 of
        # 96 experts); the experts this learner routes most to get eight times the tokens.
        with torch.no_grad():
            for layer, rt in enumerate(self.runtimes):
                mine = sorted(int(expert) for l2, expert in self.routed if int(l2) == layer)
                if self.routed_only:
                    # a learner that routes no token to the other experts: their adapters do not move
                    idx = torch.tensor(mine, dtype=torch.long)
                    for p in rt.parameters:
                        p[idx] += self.train_step * torch.randn(p[idx].shape, generator=gen, dtype=torch.float32).to(p.dtype)
                    counts = torch.zeros((int(rt.n_experts),), dtype=rt.assignment_counts.dtype)
                else:
                    for p in rt.parameters:
                        p += self.train_step * torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype)
                    counts = torch.full((int(rt.n_experts),), 8, dtype=rt.assignment_counts.dtype)
                for expert in mine:
                    counts[expert] = 64
                rt.assignment_counts += counts.to(rt.assignment_counts.device)
                rt.total_assignment_counts += counts.to(rt.total_assignment_counts.dtype).to(rt.total_assignment_counts.device)
        pending_before = {str(k.wire_key) for k in self.adapter.controller._pending_keys}
        self.adapter.after_optimizer_step(self.step)
        for k in self.adapter.controller._pending_keys:
            if str(k.wire_key) not in pending_before:
                self._captured_at.setdefault(str(k.wire_key), now)
        prev_inst = int(self.stats["versions_installed"])
        self._note_versions()
        st = self.stats
        st["boundaries"] += 1
        b_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        st["boundary_ms"] = st["boundary_ms"][-255:] + [b_ms]
        v1_plus = sum(
            1 for rt in self.runtimes for e in range(int(rt.n_experts)) if int(rt.base_versions[e]) > 0
        )
        delta_inst = int(st["versions_installed"]) - prev_inst
        st["installs_per_step"] = st["installs_per_step"][-127:] + [{
            "step": int(self.step), "ts": round(time.time(), 3),
            "installed": delta_inst, "experts_v1_plus": int(v1_plus), "boundary_ms": b_ms,
        }]

    def _note_versions(self) -> None:
        import torch

        for layer, rt in enumerate(self.runtimes):
            bank = self.banks[layer]
            for e in range(int(rt.n_experts)):
                v = int(rt.base_versions[e])
                wk = f"moe{layer}.expert{e}"
                seen = self.code_hashes.setdefault(wk, {})
                if v > 0 and str(v) not in seen:
                    codes = torch.cat([bank.t_up[e].reshape(-1), bank.t_dn[e].reshape(-1)])
                    seen[str(v)] = hashlib.sha256(codes.detach().cpu().numpy().astype("int8", copy=False).tobytes()).hexdigest()
                    self.stats["versions_installed"] += 1

    def summary(self) -> dict[str, Any]:
        from nacl.signing import SigningKey

        a = self.adapter
        out = dict(self.stats)
        out["ts"] = round(time.time(), 3)
        out["composer_id"] = self.cid
        out["participant_id"] = self.pid
        out["pubkey_hex"] = bytes(SigningKey(self.seed).verify_key).hex()
        out["routed"] = sorted([list(k) for k in self.routed])
        versions: dict[str, list] = {}
        for layer, rt in enumerate(self.runtimes):
            for e in range(int(rt.n_experts)):
                try:
                    cs = str(a._bridge.read_authoritative_state(runtime_index=layer, expert_id=e, force_checksum=False).checksum)
                except Exception:  # noqa: BLE001
                    cs = ""
                versions[f"moe{layer}.expert{e}"] = [int(rt.base_versions[e]), cs]
        out["versions"] = versions
        out["code_hashes"] = self.code_hashes
        out["step"] = self.step
        out["step_s"] = self.step_s
        out["capture_every_steps"] = self.fold_every
        out["train_step"] = self.train_step
        out["train_routed_only"] = self.routed_only
        out["rows_sent_with_zero_tokens"] = int(self.stats.get("rows_sent_with_zero_tokens", 0))
        out["peer_expert_installs"] = int(a.peer_expert_installs)
        out["degraded"] = bool(a.degraded)
        lane = getattr(a, "_expert_lane", None)
        out["lane"] = lane.summary() if lane is not None else None
        ctl = a.controller
        out["pending_keys"] = sorted(str(k.wire_key) for k in list(ctl._pending_keys))
        out["capture_gates"] = {str(k.wire_key): list(v) for k, v in list((getattr(ctl, "_capture_gates", None) or {}).items())}
        out["controller"] = {k: float(v) for k, v in sorted(dict(ctl._metrics).items())
                             if k.startswith(("captur", "evidence_", "prepare_", "poll_step_failures", "state_"))}
        # A sealed learner census: the record this client holds and what its cohort rule did with it.
        provider = getattr(ctl, "expert_census_provider", None)
        if callable(provider):
            cur = provider()
            book = getattr(ctl, "_census_cohort_book", None)
            out["census"] = {"epoch": int(cur.epoch), "learners": int(cur.learners),
                             "asked": int(getattr(book, "asked", 0) or 0),
                             "asked_without_a_census": int(getattr(book, "without_a_census", 0) or 0)}
        # Ownership epochs (when the run seals them): how many epoch records this client applied, and
        # whether its routing record is the epoch chain's block assignment.
        from mesh.runtime import active_assignment as _aa
        out["ownership_epochs_applied"] = len(getattr(a, "ownership_epoch_events", ()) or ())
        out["active_assignment"] = type(_aa.active_assignment()).__name__
        mesh = a.mesh
        if mesh is not None:
            metrics = getattr(mesh.conn, "metrics", {}) or {}
            # The kit's install path counts every frame it is handed, whoever fetched it: what came through
            # the relay's own call is that count less what the lane handed over from the peer transport.
            installed = {k: float(metrics.get(k, 0.0)) for k in ("evl_items", "evl_bytes", "evl_absolutes", "evl_consolidated")}
            via_peers = float(((out["lane"] or {}).get("peer_frame_bytes", 0)) or 0)
            out["frames_through_the_kit_install_path"] = installed
            out["sync_bytes"] = int(max(0.0, installed["evl_bytes"] - via_peers))
            out["sync_items"] = int(max(0.0, installed["evl_items"] - float(((out["lane"] or {}).get("peer_frames", 0)) or 0)))
            out["relay_client"] = {k: float(metrics.get(k, 0.0)) for k in (
                "evl_syncs", "evl_root_matches", "poll_failures", "registrations", "evl_sync_failures", "evl_items_refused",
                "evl_items_duplicate")}
            out["relay_pull_disabled"] = bool(getattr(mesh, "evl_pull_disabled", False))
        if lane is not None and "peer" in (out["lane"] or {}):
            out["peer"] = out["lane"]["peer"]
        return out

    def close(self) -> None:
        try:
            self.adapter.stop()
        finally:
            for fh in (self._signed_fh, self._record_fh):
                if fh is not None:
                    try:
                        fh.close()
                    except OSError:
                        pass


def exercise(learner: Any, step: int) -> None:
    """Called from the kit learner's loop in place of the simulator's expert client."""
    state = getattr(learner, "_real_expert", None)
    if state is None:
        with _HOOK_LOCK:
            state = getattr(learner, "_real_expert", None)
            if state is None:
                try:
                    state = RealExpertClient(learner)
                except Exception as exc:  # noqa: BLE001 - no session yet, or the run seals no owner hosts
                    learner.telemetry.refusals_by_status[f"real_expert_build:{type(exc).__name__}"] += 1
                    learner._real_expert_error = f"{type(exc).__name__}: {exc}"[:300]
                    return
                learner._real_expert = state
    rec: RealExpertClient = state
    try:
        keep = getattr(getattr(learner, "_learner_client", None), "start_keepalive", None)
        if callable(keep):
            keep()
        if not rec.routed:
            want = max(1, int(os.environ.get("MESH_SIM_KIT_EXPERT_KEYS", "8") or 8))
            j = 0
            while len(rec.routed) < want and j < want * 50:
                layer, expert, global_idx = learner._sample_routed_expert(j * 7919 + 1)
                learner._routed_experts.add(global_idx)
                rec.routed.add((int(layer), int(expert)))
                j += 1
        rec.boundary()
    except Exception as exc:  # noqa: BLE001
        learner.telemetry.refusals_by_status[f"real_expert:{type(exc).__name__}"] += 1
        rec.stats["last_round_error"] = f"{type(exc).__name__}: {exc}"[:200]
    if rec.out_dir is not None:
        try:
            tmp = rec.out_dir / f"{rec.pid[:16]}.summary.json.tmp"
            tmp.write_text(json.dumps(rec.summary()), encoding="utf-8")
            os.replace(tmp, rec.out_dir / f"{rec.pid[:16]}.summary.json")
        except OSError:
            pass
