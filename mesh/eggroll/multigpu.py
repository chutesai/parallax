"""Distributed NCCL-based ES training for EGGROLL.

Fully symmetric architecture: every GPU is a peer, no coordinator bottleneck.
Communication is AllReduce only — sub-millisecond via NCCL.

Architecture:
- Every GPU loads its own model replica and data (mmap, no IPC).
- Each GPU generates perturbations for only its assigned pairs.
- AllReduce losses (sparse fill + sum, 256 bytes for pop=64).
- Each GPU computes its partial pseudo-gradient from perturbations
  already in memory (no regeneration).
- AllReduce partial gradients (~9MB for TINY model).
- Every GPU runs identical Adam step (no param sync needed).

Result: near-linear speedup with GPU count.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from mesh.eggroll.evaluate import (
    PersistentHookEvaluator,
    premove_perturbations,
)
from mesh.eggroll.perturbation import (
    Perturbation,
    generate_population_pairs,
)
from mesh.eggroll.fitness import (
    antithetic_fitness,
    rank_based_shaping,
    z_score_normalize,
)
from mesh.eggroll.update import compute_partial_pseudo_gradient
from mesh.data.loader import TokenDataset, BatchIterator


def find_free_port() -> int:
    """Find a free TCP port for NCCL rendezvous."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def assign_pairs(rank: int, world_size: int, n_pairs: int) -> list[int]:
    """Deterministic pair assignment for a given rank.

    Distributes n_pairs across world_size workers as evenly as possible.
    Remainder pairs go to lower-ranked workers.

    Returns:
        List of pair IDs assigned to this rank.
    """
    pairs_per_worker = n_pairs // world_size
    remainder = n_pairs % world_size
    start = rank * pairs_per_worker + min(rank, remainder)
    count = pairs_per_worker + (1 if rank < remainder else 0)
    return list(range(start, start + count))


def _distributed_es_worker(rank: int, world_size: int, args_dict: dict):
    """Full ES training loop for one GPU peer.

    Every GPU runs this function. Communication is NCCL AllReduce only.
    """
    # --- Distributed init ---
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args_dict["master_port"])
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    torch.manual_seed(args_dict["seed"])

    # --- Model ---
    from mesh.model.config import MeshModelConfig
    from mesh.model.hybrid import MeshModel

    config_fn = MeshModelConfig.tiny if args_dict["model_size"] == "tiny" else MeshModelConfig.small
    config = config_fn()

    # Apply architecture overrides from args_dict
    from dataclasses import replace as dc_replace

    overrides = {}
    if args_dict.get("latent_dim", 0) > 0:
        overrides["moe_latent_dim"] = args_dict["latent_dim"]
    if args_dict.get("mtp_n_heads", 0) > 0:
        overrides["mtp_n_heads"] = args_dict["mtp_n_heads"]
        overrides["mtp_loss_weight"] = args_dict.get("mtp_loss_weight", 0.3)
    if overrides:
        config = dc_replace(config, **overrides)

    model = MeshModel(config).to(device)
    state_dict = torch.load(
        args_dict["init_checkpoint"],
        weights_only=True,
        map_location=device,
    )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if rank == 0 and (missing or unexpected):
        import warnings

        if missing:
            warnings.warn(f"Missing keys in checkpoint: {len(missing)} (new optional modules)")
        if unexpected:
            warnings.warn(f"Unexpected keys in checkpoint: {len(unexpected)}")
    model.eval()

    if args_dict.get("compile", False):
        model = torch.compile(model, fullgraph=False)

    # --- ES params ---
    es_rank = args_dict.get("es_rank", 1)
    backbone_only = args_dict.get("backbone_only", False)
    expert_only = args_dict.get("expert_only", False)
    specs = model.get_es_param_specs(
        rank=es_rank, backbone_only=backbone_only, expert_only=expert_only
    )
    param_names = [s.name for s in specs]
    es_param_set = set(param_names)

    es_params = []
    param_name_to_param: dict[str, nn.Parameter] = {}
    for name, param in model.named_parameters():
        if name in es_param_set:
            es_params.append(param)
            param_name_to_param[name] = param

    inner_optimizer = torch.optim.Adam(es_params, lr=args_dict["lr"])

    # --- Data (each GPU loads from disk independently via mmap) ---
    data_dir = Path(args_dict["data_dir"])
    train_dataset = TokenDataset(data_dir / "train.bin", seq_len=args_dict["seq_len"])
    val_dataset = TokenDataset(data_dir / "val.bin", seq_len=args_dict["seq_len"])
    train_iter = BatchIterator(
        train_dataset,
        batch_size=args_dict["batch_size"],
        batches_per_round=args_dict.get("batches_per_round", 1),
        base_seed=args_dict["seed"],
    )

    # --- Evaluator (persistent hooks, created once) ---
    sigma = args_dict["sigma"]
    lr = args_dict["lr"]
    sigma_map = {s.name: sigma * s.sigma_scale for s in specs}
    evaluator = PersistentHookEvaluator(model, param_names, sigma_map)

    pop_size = args_dict["population_size"]
    n_pairs = pop_size // 2
    use_autocast = args_dict.get("autocast", False)
    use_rank_shaping = args_dict.get("use_rank_shaping", True)
    sigma_decay = args_dict.get("sigma_decay", 1.0)
    lr_decay = args_dict.get("lr_decay", 1.0)
    n_rounds = args_dict["n_rounds"]
    eval_every = args_dict["eval_every"]
    checkpoint_every = args_dict["checkpoint_every"]

    # --- Rank 0: logging, eval, checkpointing ---
    if rank == 0:
        from mesh.utils.log import setup_logging
        from mesh.utils.metrics import perplexity, evaluate_loss, ThroughputTracker

        output_dir = Path(args_dict["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        logger = setup_logging("es_distributed")

        total_params = sum(p.numel() for p in model.parameters())
        n_es = sum(s.shape[0] * s.shape[1] for s in specs)
        logger.info(
            "Distributed ES: {} GPUs, {:,} params, {:,} ES params",
            world_size,
            total_params,
            n_es,
        )

        with open(output_dir / "config.json", "w") as f:
            json.dump(args_dict, f, indent=2, default=str)

        init_val_loss = evaluate_loss(
            model,
            val_dataset,
            args_dict.get("eval_batch_size", min(args_dict["batch_size"], 32)),
            args_dict["eval_batches"],
            args_dict["seq_len"],
            device,
        )
        logger.info(
            "Initial val loss: {:.4f} (ppl={:.1f})",
            init_val_loss,
            perplexity(init_val_loss),
        )

        tracker = ThroughputTracker()
        log_entries: list[dict] = []
        tokens_per_round = (
            args_dict["batch_size"]
            * args_dict["seq_len"]
            * args_dict.get("batches_per_round", 1)
            * pop_size
        )

        # Trust-region tracking: save best checkpoint and rollback if degraded
        best_val_loss = init_val_loss
        best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        rollback_patience = args_dict.get("rollback_patience", 3)
        rollback_counter = 0

        logger.info(
            "Distributed ES: {} rounds, pop={}, sigma={}, lr={}, {} GPUs",
            n_rounds,
            pop_size,
            sigma,
            lr,
            world_size,
        )

    dist.barrier()

    # --- Training loop ---
    try:
        for round_num in range(n_rounds):
            if rank == 0:
                tracker.start_round()

            # 1. Load batch from disk (identical on all GPUs via deterministic seed).
            batches = train_iter.get_round_batches(round_num)
            gpu_batches = [
                (ids.to(device, non_blocking=True), tgt.to(device, non_blocking=True))
                for ids, tgt in batches
            ]

            # 2. Update sigma map.
            sigma_map = {s.name: sigma * s.sigma_scale for s in specs}
            evaluator.update_sigma(sigma_map)

            # 3. Generate perturbations for assigned pairs ONLY.
            my_pairs = assign_pairs(rank, world_size, n_pairs)
            n_my_members = len(my_pairs) * 2

            all_member_perts: list[dict[str, Perturbation]] = [{} for _ in range(n_my_members)]
            my_A_pos: dict[str, torch.Tensor] = {}
            my_B_pos: dict[str, torch.Tensor] = {}

            for pg_idx, spec in enumerate(specs):
                A_pop, B_pop, signs = generate_population_pairs(
                    spec,
                    args_dict["seed"],
                    round_num,
                    pg_idx,
                    my_pairs,
                )
                # Save positive members for gradient computation.
                my_A_pos[spec.name] = A_pop[0::2]
                my_B_pos[spec.name] = B_pop[0::2]

                for local_idx in range(n_my_members):
                    all_member_perts[local_idx][spec.name] = Perturbation(
                        A=A_pop[local_idx],
                        B=B_pop[local_idx],
                        sign=signs[local_idx].item(),
                    )

            # Pre-move perturbations to GPU.
            all_member_perts = premove_perturbations(all_member_perts, device)

            # Move gradient factors to GPU.
            my_A_pos = {k: v.to(device).contiguous() for k, v in my_A_pos.items()}
            my_B_pos = {k: v.to(device).contiguous() for k, v in my_B_pos.items()}

            # 4. Build loss function.
            # When evolving expert-only, don't include MTP in fitness — MTP heads
            # are frozen and expert perturbations shouldn't be judged by MTP quality.
            # This also avoids fitness/eval mismatch (eval uses base CE only).
            expert_only = args_dict.get("expert_only", False)
            use_mtp = config.mtp_n_heads > 0 and not expert_only

            _CHUNK = 32  # Max sub-batch to avoid OOM on large vocab logits

            def make_loss_fn(batches_ref, autocast, mtp=False):
                if mtp:
                    from mesh.model.mtp import mtp_loss as _mtp_loss

                    def loss_fn(m):
                        total = torch.tensor(0.0, device=device)
                        n_chunks = 0
                        for ids, tgt in batches_ref:
                            for i in range(0, ids.size(0), _CHUNK):
                                c_ids = ids[i : i + _CHUNK]
                                c_tgt = tgt[i : i + _CHUNK]
                                main_logits, mtp_logits = m.forward_with_mtp(c_ids)
                                total = total + _mtp_loss(
                                    main_logits,
                                    mtp_logits,
                                    c_tgt,
                                    mtp_weight=config.mtp_loss_weight,
                                )
                                n_chunks += 1
                        return total / n_chunks
                else:

                    def loss_fn(m):
                        total = torch.tensor(0.0, device=device)
                        n_chunks = 0
                        for ids, tgt in batches_ref:
                            for i in range(0, ids.size(0), _CHUNK):
                                c_ids = ids[i : i + _CHUNK]
                                c_tgt = tgt[i : i + _CHUNK]
                                logits = m(c_ids)
                                loss = torch.nn.functional.cross_entropy(
                                    logits.reshape(-1, logits.size(-1)),
                                    c_tgt.reshape(-1),
                                )
                                total = total + loss
                                n_chunks += 1
                        return total / n_chunks

                if autocast:

                    def autocast_loss_fn(m):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            return loss_fn(m)

                    return autocast_loss_fn
                return loss_fn

            loss_fn = make_loss_fn(gpu_batches, use_autocast, mtp=use_mtp)

            # 4b. Differential fitness: compute baseline (unperturbed) loss.
            # Subtracting this from each member's loss gives a control-variate
            # estimator that cancels noise from backbone/embed/other experts.
            use_differential = args_dict.get("differential_fitness", False)
            baseline_loss = None
            if use_differential:
                with torch.inference_mode():
                    if use_autocast:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            baseline_loss = loss_fn(model).detach()
                    else:
                        baseline_loss = loss_fn(model).detach()

            # 5. Evaluate assigned members.
            losses = evaluator.evaluate_population(all_member_perts, loss_fn)

            # 5b. Apply differential fitness: fitness = -(loss - baseline)
            if use_differential and baseline_loss is not None:
                losses = losses - baseline_loss

            # 6. AllReduce losses.
            # Each GPU fills its pairs' positions in a global vector.
            # Since pair assignments don't overlap, SUM merges them.
            loss_vector = torch.zeros(pop_size, device=device)
            for local_idx, pair_id in enumerate(my_pairs):
                loss_vector[pair_id * 2] = losses[local_idx * 2]
                loss_vector[pair_id * 2 + 1] = losses[local_idx * 2 + 1]

            dist.all_reduce(loss_vector, op=dist.ReduceOp.SUM)

            mean_loss = loss_vector.mean().item()
            if use_differential and baseline_loss is not None:
                mean_loss = mean_loss + baseline_loss.item()  # Report actual loss

            # 7. Fitness normalization (every GPU computes identically).
            raw_fitness = -loss_vector
            if use_rank_shaping:
                fitness = rank_based_shaping(raw_fitness)
            else:
                fitness = z_score_normalize(raw_fitness)
            anti_fit = antithetic_fitness(fitness)

            # 8. Compute partial gradient + AllReduce.
            # Extract antithetic fitness for my pairs.
            my_anti_fitness = anti_fit[my_pairs].to(device)

            inner_optimizer.zero_grad()
            for spec in specs:
                partial = compute_partial_pseudo_gradient(
                    my_A_pos[spec.name],
                    my_B_pos[spec.name],
                    my_anti_fitness,
                )
                # AllReduce sums partial contributions from all GPUs.
                dist.all_reduce(partial, op=dist.ReduceOp.SUM)
                # Normalize by full population.
                grad = partial / (2 * n_pairs * sigma_map[spec.name])
                param = param_name_to_param[spec.name]
                param.grad = (-grad).to(param.dtype)

            # 9. Adam step (identical on all GPUs — same gradient, same state).
            inner_optimizer.step()

            # 9a. Quantize-commit: snap weights to int8 lattice (accumulated).
            if args_dict.get("quantize_commit", False):
                from mesh.eggroll.integer import (
                    quantize_commit_accumulated,
                    quantize_to_int8,
                )

                if not hasattr(inner_optimizer, "_int8_base"):
                    inner_optimizer._int8_base = {}
                for spec in specs:
                    param = param_name_to_param[spec.name]
                    if spec.name not in inner_optimizer._int8_base:
                        inner_optimizer._int8_base[spec.name] = quantize_to_int8(param.data).cpu()
                    param, inner_optimizer._int8_base[spec.name], _ = quantize_commit_accumulated(
                        param, inner_optimizer._int8_base[spec.name]
                    )

            # 9b. Router bias adjustment (all ranks, keeps replicas identical).
            if args_dict.get("router_bias_adjust", False) and hasattr(
                model, "forward_with_load_tracking"
            ):
                with torch.no_grad():
                    bias_ids = gpu_batches[0][0]  # use first batch's input_ids
                    model.forward_with_load_tracking(bias_ids)
                    model.adjust_router_biases(lr=0.01)

            # 10. Decay.
            sigma = max(sigma * sigma_decay, 1e-8)
            lr = max(lr * lr_decay, 1e-8)
            for pg in inner_optimizer.param_groups:
                pg["lr"] = lr

            # --- Rank 0: logging, eval, checkpoint ---
            if rank == 0:
                from mesh.utils.metrics import perplexity

                timing = tracker.end_round(tokens_per_round, evals=pop_size)
                entry: dict = {
                    "round": round_num,
                    "loss": mean_loss,
                    "ppl": perplexity(mean_loss),
                    "sigma": sigma,
                    "lr": lr,
                    "round_time": timing.get("round_time", 0),
                }

                if round_num % 10 == 0:
                    logger.info(
                        "[Round {:>4d}] loss={:.4f} ppl={:.1f} sigma={:.6f} "
                        "lr={:.6f} ({:.1f}s/round)",
                        round_num,
                        mean_loss,
                        perplexity(mean_loss),
                        sigma,
                        lr,
                        timing.get("round_time", 0),
                    )

                log_entries.append(entry)

                if (round_num + 1) % eval_every == 0 or round_num == n_rounds - 1:
                    val_loss = evaluate_loss(
                        model,
                        val_dataset,
                        args_dict.get("eval_batch_size", min(args_dict["batch_size"], 32)),
                        args_dict["eval_batches"],
                        args_dict["seq_len"],
                        device,
                    )
                    entry["val_loss"] = val_loss
                    logger.info(
                        "  EVAL [Round {:>4d}] val_loss={:.4f} ppl={:.1f}",
                        round_num,
                        val_loss,
                        perplexity(val_loss),
                    )

                    # Trust-region: track best and rollback if degraded
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_state_dict = {
                            k: v.cpu().clone() for k, v in model.state_dict().items()
                        }
                        rollback_counter = 0
                        ckpt_path = Path(args_dict["output_dir"]) / "model_best.pt"
                        torch.save(model.state_dict(), ckpt_path)
                    else:
                        rollback_counter += 1

                    if rollback_counter >= rollback_patience and rollback_patience > 0:
                        logger.warning(
                            "Trust-region rollback: {} evals without improvement "
                            "(best={:.4f}, current={:.4f}). Rolling back and cutting sigma/lr.",
                            rollback_counter,
                            best_val_loss,
                            val_loss,
                        )
                        # Broadcast rollback flag to all ranks
                        do_rollback = True
                    else:
                        do_rollback = False

                if (round_num + 1) % checkpoint_every == 0 or round_num == n_rounds - 1:
                    ckpt_path = Path(args_dict["output_dir"]) / f"checkpoint_round_{round_num}.pt"
                    torch.save(model.state_dict(), ckpt_path)

            # Sync all GPUs before next round (eval/checkpoint may desync).
            if (round_num + 1) % eval_every == 0 or round_num == n_rounds - 1:
                # Broadcast rollback decision from rank 0 to all ranks
                rollback_flag = torch.zeros(1, dtype=torch.int32, device=device)
                # do_rollback is set by rank 0 in the eval block above; default False for other ranks
                _do_rb = do_rollback if (rank == 0 and (round_num + 1) % eval_every == 0) else False
                if _do_rb:
                    rollback_flag[0] = 1
                dist.broadcast(rollback_flag, src=0)

                if rollback_flag.item() == 1:
                    # All ranks reload best state dict
                    if rank == 0:
                        best_sd_gpu = {k: v.to(device) for k, v in best_state_dict.items()}
                    else:
                        best_sd_gpu = None
                    # Rank 0 has the best state; broadcast via loading from checkpoint file
                    best_ckpt = Path(args_dict["output_dir"]) / "model_best.pt"
                    if best_ckpt.exists():
                        rollback_sd = torch.load(best_ckpt, weights_only=True, map_location=device)
                        model.load_state_dict(rollback_sd)
                    elif rank == 0:
                        model.load_state_dict(best_sd_gpu)
                    # Cut sigma and lr by 2x
                    sigma *= 0.5
                    lr *= 0.5
                    for pg in inner_optimizer.param_groups:
                        pg["lr"] = lr
                    # Reset Adam state to prevent stale momentum
                    inner_optimizer.state.clear()
                    if rank == 0:
                        rollback_counter = 0
                        logger.info(
                            "Rollback complete. New sigma={:.6f}, lr={:.6f}",
                            sigma,
                            lr,
                        )

                dist.barrier()

    finally:
        evaluator.cleanup()
        if rank == 0:
            output_dir = Path(args_dict["output_dir"])
            with open(output_dir / "training_log.json", "w") as f:
                json.dump(log_entries, f, indent=2)
            logger.success("Distributed ES complete. {} rounds.", n_rounds)
            if log_entries:
                logger.info(
                    "Final loss: {:.4f}",
                    log_entries[-1]["loss"],
                )

        dist.destroy_process_group()


def _distributed_integer_es_worker(rank: int, world_size: int, args_dict: dict):
    """Integer ES training loop for one GPU peer.

    Same distributed architecture as float ES but uses IntegerEggrollOptimizer.
    Communication: AllReduce on loss vector (float32) + AllReduce on int32 Z accumulators.
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args_dict["master_port"])
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    torch.manual_seed(args_dict["seed"])

    # --- Model ---
    from mesh.model.config import MeshModelConfig
    from mesh.model.hybrid import MeshModel

    config_fn = MeshModelConfig.tiny if args_dict["model_size"] == "tiny" else MeshModelConfig.small
    config = config_fn()

    from dataclasses import replace as dc_replace

    overrides = {}
    if args_dict.get("latent_dim", 0) > 0:
        overrides["moe_latent_dim"] = args_dict["latent_dim"]
    if args_dict.get("mtp_n_heads", 0) > 0:
        overrides["mtp_n_heads"] = args_dict["mtp_n_heads"]
        overrides["mtp_loss_weight"] = args_dict.get("mtp_loss_weight", 0.3)
    if overrides:
        config = dc_replace(config, **overrides)

    model = MeshModel(config).to(device)
    state_dict_loaded = torch.load(
        args_dict["init_checkpoint"],
        weights_only=True,
        map_location=device,
    )
    model.load_state_dict(state_dict_loaded, strict=False)
    model.eval()

    if args_dict.get("compile", False):
        model = torch.compile(model, fullgraph=False)

    # --- ES params ---
    from mesh.eggroll.integer import (
        IntegerESConfig,
        quantize_to_int8,
        dequantize_from_int8,
        apply_integer_update,
        compute_threshold,
    )
    from mesh.eggroll.fitness import (
        ternary_fitness,
        rank_based_shaping,
        antithetic_fitness,
    )
    from mesh.eggroll.perturbation import generate_population_pairs

    es_rank = args_dict.get("es_rank", 1)
    backbone_only = args_dict.get("backbone_only", False)
    expert_only = args_dict.get("expert_only", False)
    specs = model.get_es_param_specs(
        rank=es_rank, backbone_only=backbone_only, expert_only=expert_only
    )
    param_names = [s.name for s in specs]
    es_param_set = set(param_names)

    param_name_to_param_int: dict[str, nn.Parameter] = {}
    for name, param in model.named_parameters():
        if name in es_param_set:
            param_name_to_param_int[name] = param

    int_config = IntegerESConfig(
        population_size=args_dict["population_size"],
        sigma_shift=args_dict.get("sigma_shift", 8),
        alpha=args_dict.get("alpha", 0.05),
        alpha_decay=args_dict.get("alpha_decay", 1.0),
        alpha_min=args_dict.get("alpha_min", 0.01),
        fitness_mode=args_dict.get("fitness_mode", "ternary"),
        rank=es_rank,
    )

    # Quantize initial weights.
    int8_weights: dict[str, torch.Tensor] = {}
    for spec in specs:
        param = param_name_to_param_int[spec.name]
        int8_weights[spec.name] = quantize_to_int8(param.data)
        param.data.copy_(dequantize_from_int8(int8_weights[spec.name]).to(param.dtype))

    alpha = int_config.alpha

    # --- Data ---
    data_dir = Path(args_dict["data_dir"])
    train_dataset = TokenDataset(data_dir / "train.bin", seq_len=args_dict["seq_len"])
    val_dataset = TokenDataset(data_dir / "val.bin", seq_len=args_dict["seq_len"])
    train_iter = BatchIterator(
        train_dataset,
        batch_size=args_dict["batch_size"],
        batches_per_round=args_dict.get("batches_per_round", 1),
        base_seed=args_dict["seed"],
    )

    # --- Evaluator ---
    fp_scale = 1 << int_config.fixed_point_bits  # 16 for int8, 4 for int4
    effective_sigma = 1.0 / (fp_scale * (1 << int_config.sigma_shift))
    sigma_map = {s.name: effective_sigma for s in specs}
    evaluator = PersistentHookEvaluator(model, param_names, sigma_map)

    pop_size = int_config.population_size
    n_pairs = pop_size // 2
    use_autocast = args_dict.get("autocast", False)
    n_rounds = args_dict["n_rounds"]
    eval_every = args_dict["eval_every"]
    checkpoint_every = args_dict["checkpoint_every"]

    # --- Rank 0 setup ---
    if rank == 0:
        from mesh.utils.log import setup_logging
        from mesh.utils.metrics import perplexity, evaluate_loss, ThroughputTracker

        output_dir = Path(args_dict["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        logger = setup_logging("integer_es_distributed")

        total_params = sum(p.numel() for p in model.parameters())
        n_es = sum(s.shape[0] * s.shape[1] for s in specs)
        logger.info(
            "Integer ES: {} GPUs, {:,} params, {:,} ES params",
            world_size,
            total_params,
            n_es,
        )

        with open(output_dir / "config.json", "w") as f:
            import json

            json.dump(args_dict, f, indent=2, default=str)

        init_val_loss = evaluate_loss(
            model,
            val_dataset,
            args_dict.get("eval_batch_size", min(args_dict["batch_size"], 32)),
            args_dict["eval_batches"],
            args_dict["seq_len"],
            device,
        )
        logger.info(
            "Initial val loss: {:.4f} (ppl={:.1f})",
            init_val_loss,
            perplexity(init_val_loss),
        )

        tracker = ThroughputTracker()
        log_entries: list[dict] = []
        tokens_per_round = (
            args_dict["batch_size"]
            * args_dict["seq_len"]
            * args_dict.get("batches_per_round", 1)
            * pop_size
        )

    dist.barrier()

    # --- Training loop ---
    step_count = 0
    try:
        for round_num in range(n_rounds):
            if rank == 0:
                tracker.start_round()

            # 1. Load batch.
            batches = train_iter.get_round_batches(round_num)
            gpu_batches = [
                (ids.to(device, non_blocking=True), tgt.to(device, non_blocking=True))
                for ids, tgt in batches
            ]

            # 2. Generate float perturbations for evaluation (assigned pairs only).
            # Int8 factors for accumulator are derived from the SAME float factors
            # (not a separate RNG stream) to ensure alignment.
            my_pairs = assign_pairs(rank, world_size, n_pairs)
            n_my_members = len(my_pairs) * 2

            all_member_perts: list[dict[str, Perturbation]] = [{} for _ in range(n_my_members)]
            my_A_int8: dict[str, torch.Tensor] = {}
            my_B_int8: dict[str, torch.Tensor] = {}

            _FACTOR_SCALE = 40.0  # fixed scale, matches single-process path

            for pg_idx, spec in enumerate(specs):
                A_pop, B_pop, signs = generate_population_pairs(
                    spec,
                    args_dict["seed"],
                    round_num,
                    pg_idx,
                    my_pairs,
                )
                for local_idx in range(n_my_members):
                    all_member_perts[local_idx][spec.name] = Perturbation(
                        A=A_pop[local_idx],
                        B=B_pop[local_idx],
                        sign=signs[local_idx].item(),
                    )

                # Derive int8 factors from same float factors (positive members only).
                A_pos = A_pop[0::2]
                B_pos = B_pop[0::2]
                my_A_int8[spec.name] = (
                    (A_pos * _FACTOR_SCALE).round().clamp(-127, 127).to(torch.int8).to(device)
                )
                my_B_int8[spec.name] = (
                    (B_pos * _FACTOR_SCALE).round().clamp(-127, 127).to(torch.int8).to(device)
                )

            all_member_perts = premove_perturbations(all_member_perts, device)

            # 3. Build loss function.
            expert_only_int = args_dict.get("expert_only", False)
            use_mtp = config.mtp_n_heads > 0 and not expert_only_int

            _CHUNK = 32  # Max sub-batch to avoid OOM on large vocab logits

            def make_loss_fn(batches_ref, autocast, mtp=False):
                if mtp:
                    from mesh.model.mtp import mtp_loss as _mtp_loss

                    def loss_fn(m):
                        total = torch.tensor(0.0, device=device)
                        n_chunks = 0
                        for ids, tgt in batches_ref:
                            for i in range(0, ids.size(0), _CHUNK):
                                c_ids = ids[i : i + _CHUNK]
                                c_tgt = tgt[i : i + _CHUNK]
                                main_logits, mtp_logits = m.forward_with_mtp(c_ids)
                                total = total + _mtp_loss(
                                    main_logits,
                                    mtp_logits,
                                    c_tgt,
                                    mtp_weight=config.mtp_loss_weight,
                                )
                                n_chunks += 1
                        return total / n_chunks
                else:

                    def loss_fn(m):
                        total = torch.tensor(0.0, device=device)
                        n_chunks = 0
                        for ids, tgt in batches_ref:
                            for i in range(0, ids.size(0), _CHUNK):
                                c_ids = ids[i : i + _CHUNK]
                                c_tgt = tgt[i : i + _CHUNK]
                                logits = m(c_ids)
                                loss = torch.nn.functional.cross_entropy(
                                    logits.reshape(-1, logits.size(-1)),
                                    c_tgt.reshape(-1),
                                )
                                total = total + loss
                                n_chunks += 1
                        return total / n_chunks

                if autocast:

                    def autocast_loss_fn(m):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            return loss_fn(m)

                    return autocast_loss_fn
                return loss_fn

            loss_fn = make_loss_fn(gpu_batches, use_autocast, mtp=use_mtp)

            # 4. Evaluate assigned members.
            losses = evaluator.evaluate_population(all_member_perts, loss_fn)

            # 5. AllReduce losses.
            loss_vector = torch.zeros(pop_size, device=device)
            for local_idx, pair_id in enumerate(my_pairs):
                loss_vector[pair_id * 2] = losses[local_idx * 2]
                loss_vector[pair_id * 2 + 1] = losses[local_idx * 2 + 1]
            dist.all_reduce(loss_vector, op=dist.ReduceOp.SUM)

            mean_loss = loss_vector.mean().item()

            # 6. Fitness shaping (respects config.fitness_mode).
            if int_config.fitness_mode == "ternary":
                fit = ternary_fitness(loss_vector)
            else:
                raw_fitness = -loss_vector
                shaped = rank_based_shaping(raw_fitness)
                anti = antithetic_fitness(shaped)
                fit = anti.sign().to(torch.int8)

            # 7. Compute partial int32 Z + AllReduce.
            threshold = compute_threshold(
                pop_size,
                alpha,
                factor_scale=_FACTOR_SCALE,
                rank=int_config.rank,
            )
            total_updated = 0
            total_weights = 0

            # Overflow guard against TOTAL n_pairs (sum across all GPUs after AllReduce).
            r = specs[0].rank if specs else 1
            max_accum = r * n_pairs * 127 * 127
            if max_accum >= 2**31:
                raise OverflowError(
                    f"Int32 overflow possible after AllReduce: rank={r}, "
                    f"total_n_pairs={n_pairs}, max_val={max_accum} >= 2^31."
                )

            # Extract fitness for my pairs.
            my_fitness = fit[my_pairs].to(device)

            for spec in specs:
                # Partial accumulator from my pairs.
                weighted_A = (
                    my_A_int8[spec.name].to(torch.int32) * my_fitness.to(torch.int32)[:, None, None]
                )
                partial_Z = torch.einsum(
                    "nir,njr->ij", weighted_A, my_B_int8[spec.name].to(torch.int32)
                )

                # AllReduce sums partial Z from all GPUs.
                dist.all_reduce(partial_Z, op=dist.ReduceOp.SUM)

                # Apply threshold update.
                old_w = int8_weights[spec.name]
                int8_weights[spec.name] = apply_integer_update(old_w, partial_Z, threshold)
                n_updated = (int8_weights[spec.name] != old_w).sum().item()
                total_updated += n_updated
                total_weights += old_w.numel()

                # Sync model param.
                param = param_name_to_param_int[spec.name]
                param.data.copy_(dequantize_from_int8(int8_weights[spec.name]).to(param.dtype))

            # 8. Alpha decay.
            alpha = max(alpha * int_config.alpha_decay, int_config.alpha_min)
            step_count += 1

            # --- Rank 0: logging ---
            if rank == 0:
                from mesh.utils.metrics import perplexity

                timing = tracker.end_round(tokens_per_round, evals=pop_size)
                update_frac = total_updated / max(total_weights, 1)
                entry: dict = {
                    "round": round_num,
                    "loss": mean_loss,
                    "ppl": perplexity(mean_loss),
                    "alpha": alpha,
                    "update_frac": update_frac,
                    "round_time": timing.get("round_time", 0),
                }

                if round_num % 10 == 0:
                    logger.info(
                        "[Round {:>4d}] loss={:.4f} ppl={:.1f} alpha={:.4f} "
                        "update={:.3%} ({:.1f}s/round)",
                        round_num,
                        mean_loss,
                        perplexity(mean_loss),
                        alpha,
                        update_frac,
                        timing.get("round_time", 0),
                    )

                log_entries.append(entry)

                if (round_num + 1) % eval_every == 0 or round_num == n_rounds - 1:
                    val_loss = evaluate_loss(
                        model,
                        val_dataset,
                        args_dict.get("eval_batch_size", min(args_dict["batch_size"], 32)),
                        args_dict["eval_batches"],
                        args_dict["seq_len"],
                        device,
                    )
                    entry["val_loss"] = val_loss
                    logger.info(
                        "  EVAL [Round {:>4d}] val_loss={:.4f} ppl={:.1f}",
                        round_num,
                        val_loss,
                        perplexity(val_loss),
                    )

                if (round_num + 1) % checkpoint_every == 0 or round_num == n_rounds - 1:
                    ckpt_path = Path(args_dict["output_dir"]) / f"checkpoint_round_{round_num}.pt"
                    torch.save(
                        {
                            "format_version": 2,
                            "quantization": "int8_fixed_point",
                            "fixed_point_bits": int_config.fixed_point_bits,
                            "int8_weights": int8_weights,
                            "model_state_dict": model.state_dict(),
                            "step_count": step_count,
                            "alpha": alpha,
                        },
                        ckpt_path,
                    )

            if (round_num + 1) % eval_every == 0 or round_num == n_rounds - 1:
                dist.barrier()

    finally:
        evaluator.cleanup()
        if rank == 0:
            output_dir = Path(args_dict["output_dir"])
            with open(output_dir / "training_log.json", "w") as f:
                import json

                json.dump(log_entries, f, indent=2)
            logger.success("Integer ES complete. {} rounds.", n_rounds)

        dist.destroy_process_group()


def launch_distributed_es(n_gpus: int, args_dict: dict):
    """Launch distributed ES training across n_gpus.

    Spawns n_gpus processes, each running the full training loop.
    Every GPU is a symmetric peer — no coordinator bottleneck.

    Args:
        n_gpus: Number of GPUs to use (0..n_gpus-1).
        args_dict: Training config dict (must be picklable).
    """
    args_dict["master_port"] = find_free_port()
    mp.spawn(
        _distributed_es_worker,
        args=(n_gpus, args_dict),
        nprocs=n_gpus,
        join=True,
    )


def launch_distributed_integer_es(n_gpus: int, args_dict: dict):
    """Launch distributed integer ES training across n_gpus."""
    args_dict["master_port"] = find_free_port()
    mp.spawn(
        _distributed_integer_es_worker,
        args=(n_gpus, args_dict),
        nprocs=n_gpus,
        join=True,
    )


# --- Legacy support ---
# Keep MultiGPUEvaluator importable for existing tests/code that reference it.
# New code should use launch_distributed_es() instead.


class MultiGPUEvaluator:
    """Legacy class — use launch_distributed_es() for new code.

    Kept for import compatibility. The NCCL-based distributed training
    replaces this SimpleQueue-based approach with near-linear scaling.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "MultiGPUEvaluator is deprecated. Use launch_distributed_es() "
            "for near-linear multi-GPU scaling via NCCL."
        )
