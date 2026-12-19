"""Shared exact selectors for GDN2 scalar-family ownership and monitoring."""

def is_recurrent_dyn_scalar(name: str) -> bool:
    if not name.startswith("layers."):
        return False
    if ".latent_shared_mixer." in name:
        return False
    return (
        "._fast_impl.A_log" in name
        or "._fast_impl.dt_bias" in name
        or "._fast_impl.g_proj.1.bias" in name
        # The recurrent 1D norm gains ride the every-step dense lane with the
        # other recurrent scalars. They were previously claimed by
        # recurrent_obs into the canonical/hold-out lane, which has no replay
        # substep for non-matrix views -- _fast_impl.o_norm.weight trained
        # FROZEN for the whole of c32allon-08081440 (18 layers). standalone
        # _norm cannot take them: _is_standalone_norm excludes recurrent
        # addons by design.
        or "._fast_impl.o_norm." in name
        or ".m2rnn.g_norm." in name
        or ".m2rnn.decay_gate.A_log" in name
        or ".m2rnn.decay_gate.dt_bias" in name
        or name.endswith(".m2rnn.D")
        # Every remaining non-matrix recurrent param (proj biases included)
        # belongs here: the gate_fn/obs selectors are matrix-only, and NO
        # recurrent param may be bucketless -- an unbucketed bias trains
        # node-locally forever with nothing watching it. conv1d and
        # state_weight are excluded because recurrent_core_bulk owns those
        # units whole (weight AND bias); the buckets must stay disjoint.
        or (
            "._fast_impl." in name
            and not name.endswith(".weight")
            and "conv1d" not in name
        )
        or (
            ".m2rnn." in name
            and not name.endswith(".weight")
            and "conv1d" not in name
            and ".m2rnn.state_weight" not in name
        )
        or name.endswith(".decay_proj.bias")  # reference GDN2 fallback
        or name.endswith(".erase_proj.bias")  # reference GDN2 fallback
        or name.endswith(".write_proj.bias")  # reference GDN2 fallback
    )

def is_recurrent_core_bulk(name: str) -> bool:
    if not name.startswith("layers."):
        return False
    if ".latent_shared_mixer." in name:
        return False
    return (
        ".m2rnn.state_weight" in name
        or ".m2rnn.conv1d." in name
        or "._fast_impl.q_conv1d." in name
        or "._fast_impl.k_conv1d." in name
        or "._fast_impl.v_conv1d." in name
    )


def validate_scalar_writer_contract(args, env):
    """Refuse auxiliary parameter writers before starting a trunk-owned run.

    Gradient transformations remain permitted. The scalar quantile repair and
    whole-family canonical/rotfreeze managers assign parameters independently
    of trunk accounting, so they are not an additional synchronization layer.
    """
    if env.get('MESH_GDN2_SCALAR_SYNC', 'tree') != 'trunk_avg':
        return
    conflicts = []
    repair_every = int(getattr(args, 'recurrent_dyn_repair_every', 0) or 0) > 0 or bool(
        str(getattr(args, 'recurrent_dyn_repair_every_schedule', '') or '').strip())
    repair_eta = float(getattr(args, 'recurrent_dyn_repair_eta', 0) or 0) > 0 or bool(
        str(getattr(args, 'recurrent_dyn_repair_eta_schedule', '') or '').strip())
    if repair_every and repair_eta:
        conflicts.append('recurrent_dyn_scalar_quantile_repair (including scheduled activation)')
    if int(getattr(args, 'gdn2_rotfreeze_exact_sync_window', 0) or 0) > 0:
        conflicts.append('gdn2_rotfreeze_exact_sync')
    if env.get('MESH_PROD_ASYNC_SYNC', '0') == '1':
        conflicts.append('MESH_PROD_ASYNC_SYNC canonical GDN2 manager')
    if conflicts:
        raise SystemExit('GDN2 scalar trunk ownership conflicts with parameter writers: '+', '.join(conflicts))
