"""Replay of one learner window with the learner's own code, on CPU, for the spot validator.

What this is. A trunk offer's fresh lane is ``theta at the boundary capture minus Pub(base version)``
of ONE fragment, top-k per block and 4-bit quantised by `mesh.runtime.coupled_sparse_rda`
(`TrunkLearner._build_offer`). This module re-executes a window with the SAME objects a native learner
steps: the native graph (`mesh.backends.spark_gb10.tuned.build_model`), the learner's bindings
(`native_fine3_bindings`: its loss, its trunk optimizer step, its adapter optimizer step), the trunk
partition of the trunk binding (`extract_spark_trunk_params`, `build_trunk_fragments`), and the learner's
own offer builder (`TrunkLearner._build_offer`, called unbound on a shell object, so the frames, the round
trip decode and the lane norms are the learner's, not a copy of them).

What it is NOT. It runs the small CPU shape (`fine3_p2_e8_k2_d128_cpu`) only: the graph's CPU path. It is
not a GB10 replay (no CUDA kernel is exercised) and not the MLX learner. It does not fetch a published
version, a grant's blocks or an expert version from a run: the caller supplies tensors and token batches.
Its expert banks are drawn from a seed, not read from a genesis directory.

The API (everything the spot validator needs):

    stack = NativeCpuStack(ReplayRecipe(...))             one process, one stack; roles are states
    state = WindowState(pub=[...], private=None, e=None)  Pub per fragment (bf16 flat); private state
                                                          (optimizer moments, adapters, buffers) or None
                                                          for the state of a fresh learner; residual or None
    theta_end, new_state = run_window(stack, state, batches, steps, start_step=0, installs=())
    offer = encode_window(stack, fragment_id, theta_end[fragment_id], state.pub[fragment_id],
                          e_flat_or_None, version)        -> DecodedOffer
    offer.classes["rda"].pos / .vals / .g_norm / .numel   what a home decodes (rda already times g_norm)
    compare_offers(a, b)                                  the candidate statistics, per class and combined
    stack.eval_loss(pub_list, batches, private)           mean loss, nothing mutated

Bytes are never compared: the encoder writes its top-k positions in the tensor library's order. Decoded
content is compared.
"""
from __future__ import annotations

import copy
import math
import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch

SHAPE_ID = "fine3_p2_e8_k2_d128_cpu"


@dataclass(frozen=True)
class ReplayRecipe:
    """Everything that fixes the arithmetic of a window (a run seals these; here they are arguments)."""

    seed: int = 1234                 # initial weights and expert banks
    lr: float = 1e-4                 # the trunk and adapter learning rate (constant)
    weight_decay: float = 0.01
    n_fragments: int = 4
    density: float = 0.125           # fresh lane top-k density (rda and avg)
    H: int = 8                       # steps of a fragment window
    rows: int = 2                    # rows of one step
    seq: int = 1024                  # tokens of a row
    sr_run_seed: int = 4242
    trunk_max_grad_norm: float = 1.0
    node_id: int = 7
    # The three below were added for a GB10 run and have NEVER been run with other values than these:
    shape_id: str = SHAPE_ID         # a shape of optimized_recipe.OPTIMIZED_SHAPE_OVERRIDES
    device: str = "cpu"              # "cpu" or "cuda:0" (one GB10)
    ordered_reductions: bool = False # the bindings' ordered reduction kernels
    deterministic: bool | None = None  # the recipe's deterministic dispatch (None: the recipe's default)


@dataclass
class WindowState:
    pub: list                        # per fragment: flat Pub, bfloat16
    private: dict | None = None      # NativeCpuStack.private_state() or None (a fresh learner's)
    e: list | None = None            # per fragment: flat fp32 residual, or None (zeros)


@dataclass
class ClassOffer:
    pos: np.ndarray                  # int64 positions inside the fragment's flat vector, ascending
    vals: np.ndarray                 # float32 dequantised values (rda: unit direction times g_norm)
    g_norm: float                    # the lane's raw window norm (the envelope's g_norm)
    numel: int                       # elements of this class in the fragment
    fresh_bytes: int


@dataclass
class DecodedOffer:
    fragment_id: int
    version: int
    numel: int                       # elements of the fragment
    classes: dict                    # "rda" / "avg" -> ClassOffer (a class the fragment has no key of is absent)
    e_next: torch.Tensor | None = None   # the residual after this offer is accepted whole (fp32 flat)
    envelope: Any = None
    debt: np.ndarray | None = None       # the debt lanes as decoded, dense over the fragment (fp32)
    packets: Any = None                  # the wire packets of the offer: (class, "fresh" | "debt") -> bytes

    def dense(self, cls: str | None = None) -> np.ndarray:
        """The fresh lane as a dense fp32 vector over the fragment (one class, or all)."""
        out = np.zeros(self.numel, dtype=np.float32)
        for name, c in self.classes.items():
            if cls is None or cls == name:
                out[c.pos] = c.vals
        return out


def _ensure_process_group() -> None:
    import torch.distributed as dist

    if dist.is_initialized():
        return
    root = Path(tempfile.mkdtemp(prefix="spot_replay_pg_", dir=os.environ.get("SPOT_REPLAY_TMP") or None))
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    dist.init_process_group("gloo", init_method=(root / "pg").as_uri(), rank=0, world_size=1)


class NativeCpuStack:
    """The native learner's graph, optimizers and bindings on CPU, plus the trunk partition.

    One stack per process. A role (the learner, another learner, the validator, a reference replay) is a
    state: `set_trunk` / `load_private_state`. A window replayed from a restored state is bit for bit
    the window first run from it (measured: an unpublished measurement)."""

    def __init__(self, recipe: ReplayRecipe = ReplayRecipe(), *, keep_genesis: bool = True) -> None:
        # keep_genesis=False: no copy of the initial private state and trunk is kept (they double the memory
        # of a large shape); `load_private_state(None)` and `genesis_pub` then refuse. For a driver that only
        # steps the stack from its built state (`train_step`).
        from mesh.backends.spark_gb10 import BridgeNumerics, ExpertExpectation
        from mesh.backends.spark_gb10.documents import DocumentLayout
        from mesh.backends.spark_gb10.recipes import SPARK_FLEX_RECIPE, configure as configure_recipe
        from mesh.backends.spark_gb10.tuned import build_model, native_fine3_bindings
        from mesh.model.federated_relora import (
            FederatedReLoRAAdamW, FederatedReLoRAConfig, FederatedReLoRACoordinator, FederatedReLoRALayerRuntime,
        )
        from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
        from mesh.model.moe_offload import OffloadedExpertState
        from mesh.optim.muon import HybridMuonAdamW, build_muon_parameter_plan
        from mesh.participant.backends.spark_native.optimized_recipe import shape_config
        from mesh.participant.backends.spark_native.qualify import _make_paired_ternary
        from mesh.runtime.fleet_formats import adapters as FA
        from mesh.runtime.fleet_formats.tensors import TensorSpec
        from mesh.runtime.legacy_trunk_binding import build_trunk_fragments, extract_spark_trunk_params
        from mesh.runtime.trunk_syncer.learner import FragmentLayout

        self.recipe = recipe
        self._DocumentLayout = DocumentLayout
        _ensure_process_group()
        dev = str(recipe.device)
        self.device = dev
        # CUBLAS_WORKSPACE_CONFIG=:4096:8 must be in the environment before the process touches CUDA, and the
        # recipe looks at it before CUDA is initialized: configure first, then select the device (found on
        # the first run on a GB10: the other order is refused by the recipe).
        configure_recipe(SPARK_FLEX_RECIPE, deterministic_on=recipe.deterministic)
        if dev != "cpu":
            torch.cuda.set_device(0)
        cfg = shape_config(str(recipe.shape_id))
        self.model_config = cfg
        layers = cfg.hybrid_override_pattern.count("E")
        experts = int(cfg.n_routed_experts)
        inter = int(cfg.moe_intermediate_size)
        latent = int(cfg.moe_latent_dim or cfg.d_model)
        torch.manual_seed(int(recipe.seed))
        gen = torch.Generator(device="cpu").manual_seed(int(recipe.seed) + 7919)
        # the adapter recipe of the genesis export (mesh/participant/backends/spark_native/export_genesis.py)
        relora = FederatedReLoRAConfig(
            rank=32, alpha=32.0, beta1=0.9, beta2=0.95, adapter_weight_decay=0.0, restart_every_folds=0,
            merge_rule="owner_full_control_variate", persistent_heads=True, fleet_update_optimizer="linear",
            canonical_carry_rank=0, restart_every_tokens=0, fold_every_tokens=0, reanchor_tokens=0,
        )
        runtimes = []
        for ordinal in range(layers):
            # drawn on the CPU generator whatever the device, so two machines hold the same banks
            up = _make_paired_ternary(experts, inter, latent, gen, device="cpu").to(dev)
            dn = _make_paired_ternary(experts, latent, inter, gen, device="cpu").to(dev)
            state = OffloadedExpertState(
                layer_key=f"moe{ordinal}", expert_ids=list(range(experts)), n_routed_experts=experts, t_up=up, t_dn=dn,
                a_up=torch.full((experts,), 1.0 / 64.0, device=dev), a_dn=torch.full((experts,), 1.0 / 32.0, device=dev),
                masters_up={}, masters_dn={}, train_wgrads=False, owned_lids=set(), need_step_buffers=False,
            )
            # a learner that owns no expert (composer id above the owner slots), as an admitted public learner
            runtimes.append(FederatedReLoRALayerRuntime(state=state, layer_ordinal=ordinal, composer_id=100, world_size=108, config=relora))
            if dev != "cpu":   # as the learner's construction does on the accelerator
                state.compact_fp4_source()
                state._fp4_cache = state._fp4_cutlass_cache = None
        self.runtimes = runtimes
        self.adapter_optimizer = FederatedReLoRAAdamW(runtimes, relora)
        coordinator = FederatedReLoRACoordinator(runtimes, self.adapter_optimizer, composer_id=100, world_size=108)
        bridge = FederatedReLoRAAsyncBridge(coordinator, run_id="22" * 16, membership_epoch=0)
        model = build_model(config=cfg, runtimes=runtimes, device=dev, recipe_id=SPARK_FLEX_RECIPE, optimized_recipe=True)
        if cfg.tie_word_embeddings:
            from mesh.backends.spark_gb10.learner.fine3_runtime import initialize_tied_head

            initialize_tied_head(model)
        self.model = model
        named = dict(model.named_parameters())
        adapter_ids = {id(p) for r in runtimes for p in r.parameters}
        trunk_names = [n for n, p in named.items() if id(p) not in adapter_ids]
        decay = [n for n in trunk_names if named[n].ndim >= 2]
        nodecay = [n for n in trunk_names if named[n].ndim < 2]
        plan = build_muon_parameter_plan(
            model, scope="hidden", head_group_size=1, routed_expert_output_adamw=False,
            attention_modules=("mesh.model.attention", "mesh.backends.spark_gb10.graph.attention",
                               "mesh.participant.backends.spark_native.graph.attention"),
        )
        plan = replace(plan, specs=tuple(s for s in plan.specs if id(s.parameter) not in adapter_ids))
        lr = float(recipe.lr)
        # the trunk optimizer options of the genesis export
        options = dict(
            lr=lr, adamw_backend="torch", adamw_betas=(0.9, 0.999), adamw_eps=1e-8, muon_lr_multiplier=1.0,
            muon_routed_expert_lr_multiplier=1.0, muon_momentum=0.95, muon_nesterov=True, muon_ns_steps=5,
            muon_variant="scaled_muon", muon_beta2=0.95, muon_eps=1e-10, muon_momentum_dtype="int8",
            muon_state_block_size=2048, muon_max_batch_elements=32 * 1024 * 1024, muon_telemetry_every=0,
            muon_ns_dtype="bf16", muon_grad_momentum_dtype="bf16",
        )
        self.trunk_optimizer = HybridMuonAdamW(
            [dict(params=[named[n] for n in decay], lr=lr, weight_decay=float(recipe.weight_decay)),
             dict(params=[named[n] for n in nodecay], lr=lr, weight_decay=0.0)],
            plan=plan, parameter_names={id(p): n for n, p in named.items()}, adam_fp32_master=None, **options,
        )
        expectations = {}
        for i, r in enumerate(runtimes):
            for e in range(experts):
                st = bridge.read_authoritative_state(runtime_index=i, expert_id=e, force_checksum=True)
                ident = FA.ExpertIdentity("11" * 16, "22" * 16, "33" * 16, r.layer_ordinal, e, st.base_version, st.scale_version, 0, 0)
                expectations[r.layer_ordinal, e] = ExpertExpectation(ident, st.checksum, TensorSpec("factor_rows", "float32", (1, 64), ("expert", "factor")))
        numerics = BridgeNumerics(bridge, expectations=expectations,
                                  read_identity=lambda i, e: expectations[runtimes[i].layer_ordinal, e].identity)
        self._layout = [None]
        self.bindings = native_fine3_bindings(
            model=model, coordinator=coordinator, bridge=bridge, numerics=numerics, trunk_optimizer=self.trunk_optimizer,
            learning_rate=lambda _s, _t: lr, prepare_documents=lambda _b: self._layout[0],
            trunk_max_grad_norm=float(recipe.trunk_max_grad_norm), accumulation=1, discard_callback=lambda: None,
            sr_run_seed=int(recipe.sr_run_seed), optimized_recipe=True,
            **({"ordered_reductions": True} if recipe.ordered_reductions else {}),
        )
        self.bindings.refresh_execution()
        # the trunk as the trunk binding sees it, and its partition
        self.trunk = extract_spark_trunk_params(model, adapter_ids=adapter_ids)
        views, sensitive = build_trunk_fragments(self.trunk, n_fragments=int(recipe.n_fragments))
        self.fragment_views = views
        self.sensitive_names = sensitive
        self.layouts = [FragmentLayout.from_views(p, v, self.trunk, sensitive_names=sensitive) for p, v in enumerate(views)]
        self._trunk_ids = {id(p) for p in self.trunk.values()}
        self._private_model_keys = [k for k, v in model.state_dict(keep_vars=True).items() if id(v) not in self._trunk_ids]
        self._genesis_private = self.private_state() if keep_genesis else None
        self._genesis_trunk = self.get_trunk() if keep_genesis else None
        self._shell = None

    # ---- state ------------------------------------------------------------------------------------
    def private_state(self) -> dict:
        """Everything a learner holds that is in no published record: the trunk optimizer's moments, the
        adapter optimizer's, the adapters, the model's buffers, the expert assignment counters."""
        sd = self.model.state_dict()
        return dict(
            model={k: sd[k].detach().clone() for k in self._private_model_keys},
            trunk_optimizer=copy.deepcopy(self.trunk_optimizer.state_dict()),
            adapter_optimizer=copy.deepcopy(self.adapter_optimizer.state_dict()),
            counts=[(r.assignment_counts.clone(), r.total_assignment_counts.clone()) for r in self.runtimes],
        )

    def load_private_state(self, state: Mapping[str, Any] | None) -> None:
        state = self._genesis_private if state is None else state
        if state is None:
            raise RuntimeError("this stack was built with keep_genesis=False: it holds no initial private state")
        self.model.load_state_dict({k: v.clone() for k, v in state["model"].items()}, strict=False)
        self.trunk_optimizer.load_state_dict(copy.deepcopy(state["trunk_optimizer"]))
        self.adapter_optimizer.load_state_dict(copy.deepcopy(state["adapter_optimizer"]))
        with torch.no_grad():
            for r, (a, b) in zip(self.runtimes, state["counts"]):
                r.assignment_counts.copy_(a)
                r.total_assignment_counts.copy_(b)
        self.bindings.refresh_execution()

    def genesis_pub(self) -> list:
        """Version 0 of every fragment: the initial trunk, as published (bfloat16)."""
        if self._genesis_trunk is None:
            raise RuntimeError("this stack was built with keep_genesis=False: it holds no initial trunk")
        return [lay.flatten({v.key: v.select(self._genesis_trunk[v.name]) for v in lay.views}, dtype=torch.bfloat16, device="cpu")
                for lay in self.layouts]

    def get_trunk(self) -> dict:
        return {n: p.detach().clone() for n, p in self.trunk.items()}

    def get_fragment(self, fragment_id: int) -> torch.Tensor:
        """The live fp32 flat vector of one fragment (a copy)."""
        lay = self.layouts[fragment_id]
        return lay.flatten({v.key: v.select(self.trunk[v.name]).detach() for v in lay.views}, dtype=torch.float32, device="cpu")

    @torch.no_grad()
    def set_fragment(self, fragment_id: int, flat: torch.Tensor) -> None:
        """Overwrite one fragment's live weights (an install: the learner copies Pub over theta)."""
        lay = self.layouts[fragment_id]
        named = lay.named(flat)
        for v in lay.views:
            v.select(self.trunk[v.name]).copy_(named[v.key].to(device=self.device, dtype=torch.float32))

    def snapshot_fragment(self, fragment_id: int) -> dict:
        lay = self.layouts[fragment_id]
        return {v.key: v.select(self.trunk[v.name]).detach().clone() for v in lay.views}

    # ---- arithmetic -------------------------------------------------------------------------------
    def _prepare(self, batch, step: int):
        x, y, m = batch
        rows, seq = int(x.shape[0]), int(x.shape[1])
        if self.device != "cpu":
            x, y, m = x.to(self.device), y.to(self.device), m.to(self.device)
        self._layout[0] = self._DocumentLayout(int(step), rows, seq, tuple((0,) for _ in range(rows)))
        meta = SimpleNamespace(batch_id=int(step), rows=rows, seq_len=seq, mask=bytes(m.reshape(-1).to(torch.uint8).cpu().tolist()))
        self.bindings.zero_grad()
        self.bindings.prepare_batch(meta)
        return x, y, m, rows

    def train_step(self, batch, step: int) -> float:
        """One learner step, in the order of `SparkBackend.step`: zero, per microbatch loss and backward
        under the stochastic rounding seed scope, the head's deferred step, the optimizer step."""
        b = self.bindings
        x, y, m, rows = self._prepare(batch, step)
        mb = b.microbatch_rows or rows
        tokens = int(m.sum())
        total = 0.0
        for sub, start in enumerate(range(0, rows, mb)):
            with b.microbatch_scope(int(step), sub):
                loss = b.loss_sum(x[start:start + mb], y[start:start + mb], m[start:start + mb], int(step))
                total += float(loss.detach())
                (loss / tokens / b.accumulation).backward()
                if b.finish_microbatch is not None:
                    b.finish_microbatch()
        if b.after_backward is not None:
            b.after_backward()
        b.optimizer_step(int(step), tokens)
        return total / max(1, tokens)

    @torch.no_grad()
    def _loss_only(self, batch, step: int) -> tuple[float, int]:
        b = self.bindings
        x, y, m, rows = self._prepare(batch, step)
        mb = b.microbatch_rows or rows
        total = 0.0
        for sub, start in enumerate(range(0, rows, mb)):
            with b.microbatch_scope(int(step), sub):
                total += float(b.loss_sum(x[start:start + mb], y[start:start + mb], m[start:start + mb], int(step)))
        b.zero_grad()   # drops the head's transient cache and the per step assignment counts
        from mesh.participant.backends.spark_native import optimized_recipe as opt_rec

        opt_rec.clear_step_caches()
        return total, int(m.sum())

    def eval_loss(self, pub: Sequence[torch.Tensor], batches: Sequence, private: Mapping[str, Any] | None, *, step: int = 0) -> float:
        """Mean loss per token of the trunk `pub` (flat per fragment, any float dtype) on `batches`, with the
        given private state (adapters, router buffers). Leaves the stack in that state; the caller restores
        whatever role it runs next."""
        self.load_private_state(private)
        for f, flat in enumerate(pub):
            self.set_fragment(f, flat.to(torch.float32))
        self.bindings.refresh_execution()
        total, tokens = 0.0, 0
        for batch in batches:
            t, n = self._loss_only(batch, step)
            total += t
            tokens += n
        return total / max(1, tokens)


def run_window(stack: NativeCpuStack, state: WindowState, batches: Sequence, steps: int, *, start_step: int = 0,
               installs: Sequence[tuple[int, int, torch.Tensor]] = (), theta_start: Sequence[torch.Tensor] | None = None,
               capture: Sequence[tuple[int, int]] = ()):
    """Run `steps` learner steps from `state` on `batches` and return (theta_end, new_state[, captures]).

    Start: every fragment's live weights are Pub (the learner's install copies Pub over theta) unless
    `theta_start` gives another fragment's live weights (the learner's own, mid window); the private state
    is `state.private` (None: a fresh learner's). `installs`: (after how many steps of this window,
    fragment, new Pub) for fragments that install inside the window. `capture`: (after how many steps,
    fragment) live vectors to return besides the end state (a learner that stopped early).
    theta_end: per fragment the flat fp32 live vector after the last step."""
    if len(batches) < int(steps):
        raise ValueError(f"{steps} steps need {steps} batches, {len(batches)} given")
    stack.load_private_state(state.private)
    for f, flat in enumerate(state.pub if theta_start is None else theta_start):
        stack.set_fragment(f, flat.to(torch.float32))
    stack.bindings.refresh_execution()
    by_step: dict[int, list] = {}
    for after, frag, new_pub in installs:
        by_step.setdefault(int(after), []).append((int(frag), new_pub))
    want = {}
    for after, frag in capture:
        want.setdefault(int(after), []).append(int(frag))
    captured = {}
    losses = []
    for i in range(int(steps)):
        for frag, new_pub in by_step.get(i, ()):
            stack.set_fragment(frag, new_pub.to(torch.float32))
        losses.append(stack.train_step(batches[i], int(start_step) + i))
        for frag in want.get(i + 1, ()):
            captured[(i + 1, frag)] = stack.get_fragment(frag)
    theta_end = [stack.get_fragment(f) for f in range(len(stack.layouts))]
    new_state = WindowState(pub=list(state.pub), private=stack.private_state(), e=state.e)
    new_state.losses = losses  # type: ignore[attr-defined]
    if capture:
        return theta_end, new_state, captured
    return theta_end, new_state


def _learner_shell(stack: NativeCpuStack, version_density: float | None = None):
    """A `TrunkLearner` that was never started: only what `_build_offer` reads."""
    from mesh.runtime.trunk_syncer import wire
    from mesh.runtime.trunk_syncer.learner import LearnerConfig, TrunkLearner

    r = stack.recipe
    shell = TrunkLearner.__new__(TrunkLearner)
    shell.cfg = LearnerConfig(H=int(r.H), density_schedule=((0, float(r.density)),), sensitive_density=float(r.density))
    shell.device = torch.device("cpu")
    shell.run_epoch = 0
    shell.node_id = int(r.node_id)
    shell._lane_packet_cls = wire.LanePacket
    shell._envelope_cls = wire.Envelope
    shell.grant_citations = None
    shell._step_s_ema = 0.0
    shell._pacing_report = None
    shell._mlock = threading.Lock()
    shell._m = {}
    return shell


def encode_window(stack: NativeCpuStack, fragment_id: int, theta_end: torch.Tensor | Mapping[str, torch.Tensor],
                  pub: torch.Tensor, e: torch.Tensor | None, version: int, *, steps: int | None = None,
                  tokens: int | None = None, node_id: int | None = None) -> DecodedOffer:
    """The offer a learner builds at a boundary of `fragment_id` on base `version`, decoded as a home
    decodes it. `theta_end`: the fragment's live weights at the capture (flat fp32, or the per key
    snapshot); `pub`: Pub(version), flat bfloat16; `e`: the residual (None: zeros).
    Runs `TrunkLearner._build_offer` itself."""
    from mesh.runtime.trunk_syncer.learner import CLASS_RDA, TrunkLearner, _EncodeJob, _Pending, _Slot

    if stack._shell is None:
        stack._shell = _learner_shell(stack)
    shell = stack._shell
    if node_id is not None:
        shell.node_id = int(node_id)
    lay = stack.layouts[fragment_id]
    snapshot = theta_end if isinstance(theta_end, Mapping) else {k: t.clone() for k, t in lay.named(theta_end.to(torch.float32)).items()}
    e_flat = torch.zeros(lay.numel, dtype=torch.float32) if e is None else e.to(torch.float32)
    pub_flat = pub.to(torch.bfloat16)
    digest = lay.digest(pub_flat)
    slot = _Slot(layout=lay, pub=pub_flat, version=int(version), digest=digest, e=e_flat)
    r = stack.recipe
    c_steps = int(r.H if steps is None else steps)
    c_tokens = int(c_steps * r.rows * r.seq if tokens is None else tokens)
    pend = _Pending(offer_id=f"spot-f{fragment_id}-v{int(version)}", incarnation=1, version=int(version), step=0,
                    created_at=0.0, base_digest=digest)
    job = _EncodeJob(fragment_id=int(fragment_id), pending=pend, snapshot=snapshot, step=0, c_tokens=c_tokens,
                     c_steps=c_steps, schedule_step=int(version) * int(r.H))
    with torch.no_grad():
        built = TrunkLearner._build_offer(shell, slot, pend, job, pub_flat, e_flat, pre_scale={}, forced={}, term=1)
    if built is None:
        raise ValueError("non-finite window")
    env, packets, deltas, fresh_rt, debt_rt, _per_class, raw_norms, _e_norms = built
    classes: dict[str, ClassOffer] = {}
    e_next = e_flat.clone()
    e_named = lay.named(e_next)
    debt_dense = torch.zeros(lay.numel, dtype=torch.float32)
    debt_named = lay.named(debt_dense)
    for lane in env.lanes:
        keys = lay.keys_of_class(lane.cls)
        pos_parts, val_parts = [], []
        n_cls = 0
        for key in keys:
            off = lay.offsets[lay.key_order.index(key)]
            flat = fresh_rt[key].reshape(-1)
            nz = torch.nonzero(flat, as_tuple=False).reshape(-1)
            pos_parts.append((nz + off).numpy().astype(np.int64))
            val_parts.append(flat[nz].numpy().astype(np.float32))
            n_cls += int(flat.numel())
            e_named[key].add_(deltas[key].to(torch.float32)).sub_(fresh_rt[key]).sub_(debt_rt[key])
            debt_named[key].copy_(debt_rt[key])
        pos = np.concatenate(pos_parts) if pos_parts else np.zeros(0, np.int64)
        vals = np.concatenate(val_parts) if val_parts else np.zeros(0, np.float32)
        order = np.argsort(pos, kind="stable")
        classes[lane.cls] = ClassOffer(pos=pos[order], vals=vals[order], g_norm=float(lane.g_norm), numel=n_cls,
                                       fresh_bytes=int(lane.fresh_bytes))
    return DecodedOffer(fragment_id=int(fragment_id), version=int(version), numel=int(lay.numel), classes=classes,
                        e_next=e_next, envelope=env, debt=debt_dense.numpy().copy(), packets=_wire_packets(env, packets))


def _wire_packets(env: Any, packets: Any) -> dict:
    """(class, "fresh" | "debt") -> bytes, whatever container the offer builder returned."""
    out: dict = {}
    if isinstance(packets, Mapping):
        for k, v in packets.items():
            if isinstance(k, tuple) and len(k) == 2:
                out[(str(k[0]), str(k[1]))] = bytes(v)
            else:                                       # keyed by content id
                for ln in env.lanes:
                    if str(k) == str(ln.fresh_cid):
                        out[(ln.cls, "fresh")] = bytes(v)
                    elif ln.debt_cid and str(k) == str(ln.debt_cid):
                        out[(ln.cls, "debt")] = bytes(v)
    else:
        for pk in packets or ():
            out[(str(getattr(pk, "cls", "")), str(getattr(pk, "kind", getattr(pk, "lane", "fresh"))))] = bytes(getattr(pk, "data", getattr(pk, "blob", b"")))
    return out


def apply_offer(pub: torch.Tensor, offers: Sequence[np.ndarray | DecodedOffer]) -> torch.Tensor:
    """Pub plus the plain mean of the given offers (fresh lane plus debt lane as decoded), rounded to
    bfloat16. NOT the home's merge: no weights, no outer step, no guards; the measurement driver's
    stand-in for a fleet."""
    acc = np.zeros(int(pub.numel()), dtype=np.float64)
    for o in offers:
        if isinstance(o, DecodedOffer):
            acc += o.dense().astype(np.float64)
            if o.debt is not None:
                acc += o.debt.astype(np.float64)
        else:
            acc += np.asarray(o).astype(np.float64)
    acc /= max(1, len(offers))
    return (pub.to(torch.float32) + torch.from_numpy(acc.astype(np.float32))).to(torch.bfloat16)


# ---- the candidate statistics ---------------------------------------------------------------------

def compare_vectors(a: np.ndarray, b: np.ndarray) -> dict:
    """Statistics between a learner's dense fresh lane `a` and a reference `b` over the same elements."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    sa, sb = a != 0, b != 0
    inter = int(np.count_nonzero(sa & sb))
    union = int(np.count_nonzero(sa | sb))
    na = float(np.sqrt(np.sum(a.astype(np.float64) ** 2)))
    nb = float(np.sqrt(np.sum(b.astype(np.float64) ** 2)))
    both = sa & sb
    out = dict(
        exact=bool(np.array_equal(a, b)),
        support_equal=bool(np.array_equal(sa, sb)),
        jaccard=(inter / union) if union else 1.0,
        sign_agreement=(float(np.mean(np.sign(a[both]) == np.sign(b[both]))) if inter else float("nan")),
        cosine=(float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb)) if na > 0 and nb > 0 else 0.0),
        norm_ratio=(na / nb) if nb > 0 else float("inf"),
        rel_l2=(float(np.sqrt(np.sum((a.astype(np.float64) - b.astype(np.float64)) ** 2)) / max(na, nb)) if max(na, nb) > 0 else 0.0),
        norm_a=na, norm_b=nb, nnz_a=int(np.count_nonzero(sa)), nnz_b=int(np.count_nonzero(sb)),
    )
    return out


def compare_offers(a: DecodedOffer, b: DecodedOffer) -> dict:
    """`compare_vectors` per class and over the whole fragment ("all")."""
    out = {"all": compare_vectors(a.dense(), b.dense())}
    for cls in sorted(set(a.classes) | set(b.classes)):
        out[cls] = compare_vectors(a.dense(cls), b.dense(cls))
        out[cls]["g_norm_a"] = float(a.classes[cls].g_norm) if cls in a.classes else 0.0
        out[cls]["g_norm_b"] = float(b.classes[cls].g_norm) if cls in b.classes else 0.0
    return out


def offer_digest_parts(offer: DecodedOffer) -> dict:
    """Content hashes of a decoded offer (positions, value bits, lane norm bits), for cross process checks."""
    import hashlib
    import struct

    out = {}
    for cls, c in sorted(offer.classes.items()):
        h = hashlib.sha256()
        h.update(c.pos.astype("<i8").tobytes())
        h.update(c.vals.astype("<f4").tobytes())
        out[cls] = dict(sha256=h.hexdigest(), nnz=int(c.pos.size), g_norm_bits=struct.pack("<d", float(c.g_norm)).hex())
    return out
