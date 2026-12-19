"""CPU quality A/B tests, with verbatim pre-change pair8 reference functions."""
import itertools
import math

import pytest
import torch

from mesh.model import federated_relora as fr
from mesh.model import moe_grouped as grouped
from mesh.model.moe_offload import _ternary_quantize_master
from mesh.model.row_scales import QuantizerFormat
from mesh.model.quantizer_policy import decay_nonkept_pairs

_ORACLE_FEDERATED_RELORA = r'''
def _ternary_24_keep_mask(
    code: torch.Tensor, master: torch.Tensor, *, alpha: float | None = None,
    previous_codes: torch.Tensor | None = None, hysteresis: float = 0.0,
) -> torch.Tensor:
    """The pair SUPPORT of `_enforce_ternary_24` as a ``[groups, 4]`` bool
    mask (which of the 4 pairs of every 8-element group are kept), computed
    exactly as the projection does; exposed so the element band can tell a
    kept pair with zeros inside from a dropped pair."""
    if not math.isfinite(hysteresis) or hysteresis < 0:
        raise ValueError("ternary projection hysteresis must be finite and non-negative")
    _check_ternary_hysteresis(hysteresis)
    if hysteresis > 0 and alpha is None:
        raise ValueError("ternary projection hysteresis requires alpha")
    flat = code.reshape(-1, 4, 2)
    magnitude = master.reshape(-1, 4, 2).abs()
    if alpha is None:
        mag = (magnitude * (flat != 0)).sum(dim=-1)
    else:
        if not bool(torch.isfinite(torch.as_tensor(alpha)).all()) or bool((torch.as_tensor(alpha) <= 0).any()):
            raise ValueError("ternary projection alpha must be finite and positive")
        if isinstance(alpha, torch.Tensor) and alpha.numel() > 1:
            alpha = alpha.to(master.device).reshape(-1, 1).expand_as(master).reshape(-1, 4, 2)
        mag = ((2.0 * alpha * magnitude - alpha * alpha).clamp_min(0)
               * (flat != 0)).sum(dim=-1)
    if hysteresis > 0 and previous_codes is not None:
        if previous_codes.shape != code.shape:
            raise ValueError("previous ternary codes must match the code shape")
        incumbent = previous_codes.to(code.device).reshape(-1, 4, 2).ne(0).any(-1)
        # Stable ordering puts incumbents first at the exact margin boundary.
        # Top-2 also bounds the support if a legacy prior has >2 active pairs.
        priority = incumbent.to(torch.int8).argsort(dim=-1, descending=True, stable=True)
        bonus = hysteresis * alpha * alpha
        if isinstance(bonus, torch.Tensor) and bonus.ndim == 3:
            bonus = bonus[..., 0]
        score = mag + incumbent * bonus
        ranked = score.gather(-1, priority).argsort(dim=-1, descending=True, stable=True)
        order = priority.gather(-1, ranked)
    else:
        order = mag.argsort(dim=-1, descending=True)
    keep = torch.zeros_like(mag, dtype=torch.bool)
    keep.scatter_(-1, order[:, :2], True)
    return keep

def _apply_ternary_24_keep(code: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    flat = code.reshape(-1, 4, 2)
    return torch.where(keep.unsqueeze(-1), flat, torch.zeros_like(flat)).reshape(code.shape)

def _enforce_ternary_24(
    code: torch.Tensor, master: torch.Tensor, *, alpha: float | None = None,
    previous_codes: torch.Tensor | None = None, hysteresis: float = 0.0,
) -> torch.Tensor:
    """Project codes onto the sm120 FP4 PAIR-granular sparse pattern.

    Blackwell FP4 structured sparsity operates on aligned element PAIRS
    (probed on PRO 6000, cuSPARSELt 0.8.1, 2026-08-20): per aligned group
    of 8 elements (4 pairs) at most 2 pairs may be nonzero; values inside
    a kept pair are free, including zero. Element-wise 2-of-4 singles is
    NOT the fp4 hardware contract — straddling patterns silently lose the
    odd element at compression.

    With alpha supplied, codes must be nearest ternary quantization at
    that scale. Choose pairs by squared-error improvement over zero:
    sum(max(0, 2*alpha*abs(master) - alpha**2)). This lets gradient pressure
    move support while minimizing the fixed-scale reconstruction error.
    alpha=None preserves legacy callers that only request a legal mask.

    Positive hysteresis gives previously nonzero pairs a hysteresis*alpha**2
    score advantage. A challenger must strictly exceed that advantage to
    evict an incumbent; remaining slots use the same top-2 rule. This only
    remembers pair support, not signs or zeros within a pair. Zero hysteresis
    takes the exact legacy path, including its tie ordering.
    """
    keep = _ternary_24_keep_mask(
        code, master, alpha=alpha, previous_codes=previous_codes, hysteresis=hysteresis,
    )
    return _apply_ternary_24_keep(code, keep)

def _ternary_element_band(
    master: torch.Tensor, alpha, previous_codes: torch.Tensor, hysteresis: float,
    codes: torch.Tensor, keep: torch.Tensor,
) -> torch.Tensor:
    """NEXT.md §6.0(c): the element-level incumbent band, the second discrete
    level of the single `ternary_hysteresis` control h (the pair-support
    bonus in `_ternary_24_keep_mask` is the first).

    Order (design ruling 2026-09-19): RoundClip first, then pair support by
    reconstruction gain over those codes (plus the pair bonus), then this band
    ONLY inside pairs kept on BOTH the previous and the current fold. Inside
    such a pair every element keeps its previous zero/nonzero state unless the
    reconstruction gain of switching exceeds h*alpha_row^2: a previously-zero
    element becomes nonzero only when |m| > alpha_row*(1+h)/2 and a
    previously-nonzero element becomes zero only when |m| < alpha_row*(1-h)/2;
    the sign of a nonzero element always follows the master (no sign
    hysteresis beyond the dead zone). Elements of pairs NOT kept previously
    have no incumbency and stay at plain RoundClip (pair ENTRY is governed by
    the pair bonus alone); pairs not kept now stay zero. ``alpha`` is a scalar
    (two-scalar fallback) or the per-output-row vector; callers skip the band
    at h == 0 or without previous codes (legacy bytes bit-identical).
    """
    if isinstance(alpha, torch.Tensor) and alpha.numel() > 1:
        if alpha.numel() != master.shape[0]:
            raise ValueError("element band alpha must carry one scale per output row")
        alpha = alpha.to(master.device, torch.float32).reshape(-1, 1)
    else:
        alpha = float(alpha)
    if previous_codes.numel() != master.numel():
        raise ValueError("previous ternary codes must match the master shape")
    prior = previous_codes.to(master.device).reshape_as(master)
    prior_kept = prior.reshape(-1, 4, 2).ne(0).any(-1)                       # [groups, 4]
    both = (prior_kept & keep).unsqueeze(-1).expand(-1, 4, 2).reshape(master.shape)
    incumbent = prior != 0
    magnitude = master.abs()
    enter = magnitude > alpha * ((1.0 + hysteresis) / 2.0)
    stay = magnitude >= alpha * ((1.0 - hysteresis) / 2.0)
    nonzero = torch.where(incumbent, stay, enter)
    banded = torch.where(nonzero, torch.sign(master), torch.zeros_like(master)).to(torch.int8)
    return torch.where(both, banded, codes)

def requantize_masters(
    masters,
    old_alphas,
    *,
    scale_policy: str,
    scale_ema: float,
    scale_update_every: int,
    fold_number: int,
    permit_scale_update: bool,
    ternary_24: bool,
    previous_codes: torch.Tensor | None = None,
    hysteresis: float = 0.0,
    policy=None,
) -> tuple[tuple[torch.Tensor, ...], tuple[float, ...], dict[str, float | int]]:
    """The fold's requantization as a PURE function of its inputs (the math of
    `FederatedReLoRACoordinator._requantize_item`, byte for byte): ternary
    codes + per-matrix alphas + the quantization telemetry. CPU-safe, no
    coordinator state: the background fold pipeline runs it on master
    SNAPSHOTS off the training thread and the synchronous path runs it on the
    live fp32 views -- same bytes either way (tests/test_federated_relora_fold_pipeline.py)."""
    update_scale = permit_scale_update and (
        scale_policy == "dynamic"
        or (scale_policy == "macro_ema" and int(fold_number) % int(scale_update_every) == 0)
    )
    codes = []
    new_alphas = []
    residual_sq = master_sq = 0.0
    scale_changed = 0
    near_threshold = near_total = near_zero = 0   # r36 telemetry
    ls_max_relative_change = 0.0
    flip_counts: dict[str, int] = {}
    # Previous codes serve the incumbent bonus and the element band (h > 0)
    # and, at any h, the §6.0 flip decomposition telemetry.
    previous = (
        previous_codes.reshape(-1).split([m.numel() for m in masters])
        if ternary_24 and previous_codes is not None
        else [None] * len(masters)
    )
    for master, old_alpha, prior in zip(masters, old_alphas, previous, strict=True):
        if isinstance(old_alpha, torch.Tensor) and old_alpha.numel() > 1:
            old_alpha = old_alpha.to(master.device).float()
            target = master.abs().mean(-1).clamp_min(1e-5)
            refresh = permit_scale_update and policy is not None and policy.ls_refresh
            new_alpha = (scale_ema * old_alpha + (1 - scale_ema) * target
                         if update_scale and scale_policy == "macro_ema"
                         else target if update_scale else old_alpha)
            if refresh:
                new_alpha = old_alpha
            new_alpha = new_alpha.half().float()
            code = (master / new_alpha[:, None]).round().clamp(-1, 1).to(torch.int8)
            if ternary_24:
                keep = _ternary_24_keep_mask(code, master, alpha=new_alpha,
                    hysteresis=hysteresis,
                    previous_codes=None if prior is None else prior.reshape_as(code))
                code = _apply_ternary_24_keep(code, keep)
                if prior is not None and hysteresis > 0:
                    # §6.0(c): element band inside pairs kept on both sides,
                    # with the scale the support was selected with.
                    code = _ternary_element_band(master, new_alpha, prior, hysteresis, code, keep)
            if refresh:
                from mesh.model.quantizer_policy import fit_row_scales
                new_alpha = fit_row_scales(master, code, old_alpha, policy.ls_bound)
                ls_max_relative_change = max(ls_max_relative_change, float((new_alpha / old_alpha - 1).abs().max()))
            residual_sq += float((master - code.float() * new_alpha[:, None]).square().sum())
            master_sq += float(master.square().sum())
            scale_changed += int((new_alpha != old_alpha).any())
            try:   # r36 telemetry (isolated; bytes above are already final)
                _x = (master / new_alpha[:, None]).abs_()
                _nz = (_x < 0.5).sum(); _nt = ((_x - 0.5).abs_() < _NEAR_THRESHOLD_BAND).sum()
                _pair = torch.stack((_nz, _nt)).tolist()
                if near_total >= 0:
                    near_zero += int(_pair[0]); near_threshold += int(_pair[1]); near_total += int(_x.numel())
                del _x, _nz, _nt
            except Exception:  # noqa: BLE001
                near_total = -1
            if prior is not None:
                for name, value in _ternary_flip_classes(prior, code).items():
                    flip_counts[name] = flip_counts.get(name, 0) + value
            codes.append(code)
            new_alphas.append(new_alpha)
            continue
        target_alpha = float(master.abs().mean().clamp_min(1e-5).item())
        if update_scale:
            if scale_policy == "macro_ema":
                new_alpha = float(scale_ema) * float(old_alpha) + (1.0 - float(scale_ema)) * target_alpha
            else:
                new_alpha = target_alpha
        else:
            new_alpha = max(1e-5, float(old_alpha))
        code = torch.round(master / new_alpha).clamp_(-1, 1).to(torch.int8)
        if ternary_24:
            keep = _ternary_24_keep_mask(
                code, master, alpha=new_alpha, hysteresis=hysteresis,
                previous_codes=None if prior is None else prior.reshape_as(code),
            )
            code = _apply_ternary_24_keep(code, keep)
            if prior is not None and hysteresis > 0:
                code = _ternary_element_band(master, new_alpha, prior, hysteresis, code, keep)
        residual = master - code.float() * new_alpha
        residual_sq += float(residual.square().sum().item())
        master_sq += float(master.square().sum().item())
        scale_changed += int(new_alpha != old_alpha)
        try:   # r36 telemetry (isolated; bytes above are already final)
            _x = (master / new_alpha).abs_()
            _nz = (_x < 0.5).sum(); _nt = ((_x - 0.5).abs_() < _NEAR_THRESHOLD_BAND).sum()
            _pair = torch.stack((_nz, _nt)).tolist()
            if near_total >= 0:
                near_zero += int(_pair[0]); near_threshold += int(_pair[1]); near_total += int(_x.numel())
            del _x, _nz, _nt
        except Exception:  # noqa: BLE001
            near_total = -1
        if prior is not None:
            for name, value in _ternary_flip_classes(prior, code).items():
                flip_counts[name] = flip_counts.get(name, 0) + value
        codes.append(code)
        new_alphas.append(new_alpha)
    return (
        tuple(codes),
        tuple(new_alphas),
        {
            "fold_hysteresis_margin": float(hysteresis),
            "quant_residual_norm": math.sqrt(residual_sq),
            "master_norm": math.sqrt(master_sq),
            "scale_changed": scale_changed,
            # r36: share of masters within +-0.1 (in alpha units) of the 0.5 exposure threshold --
            # the pool that any fold can flip; a saturating cumulative code change with a large
            # pool means the updates hover instead of drifting
            "quant_near_threshold_frac": (near_threshold / near_total) if near_total > 0 else float("nan"),
            # Sparse-BitNet (arXiv 2603.05168) "near-zero mass" P(|m|/alpha < 0.5): a ternary QAT that is
            # learning polarizes (this mass falls over training); a hovering one keeps it flat
            "quant_near_zero_mass": (near_zero / near_total) if near_total > 0 else float("nan"),
            **flip_counts,
            **({"fold_ls_refresh": int(policy.ls_refresh), "fold_ls_bound": policy.ls_bound,
                "fold_ls_max_relative_change": ls_max_relative_change}
               if policy is not None and policy.ls_refresh else {}),
            **({'fold_support_decay': policy.support_decay}
               if policy is not None and policy.support_decay else {}),
        },
    )
'''

_ORACLE_MOE_GROUPED = r'''
def _enforce_ternary_24(codes: torch.Tensor, detached: torch.Tensor) -> torch.Tensor:
    """Project ternary codes onto the sm120 FP4 structured-sparse pattern.

    Blackwell FP4 sparsity is PAIR-granular (probed on PRO 6000, cuSPARSELt
    0.8.1, 2026-08-20): within every aligned group of 8 elements (4 pairs),
    at most 2 pairs may be nonzero; values inside a kept pair are free
    (including zero — half-pairs compress exactly). Element-wise 2-of-4
    singles, the textbook 2:4 rule, is NOT the fp4 contract: patterns that
    straddle pairs silently lose the odd element at compression.

    Keep the 2 pairs with the largest combined |master| mass per group of
    8 and zero the rest. Masters adapt through the straight-through
    estimator, so the projection is trainable-in rather than a one-shot
    accuracy cliff.
    """
    last = codes.shape[-1]
    if last % 8 != 0:
        return codes
    lead = codes.shape[:-1]
    g_codes = codes.view(*lead, last // 8, 4, 2)
    mag = detached.abs().view(*lead, last // 8, 4, 2)
    # Rank pairs by combined master mass, but never keep a pair whose codes
    # are both already zero.
    pair_mag = (mag * (g_codes != 0)).sum(dim=-1)
    keep_pairs = torch.zeros_like(pair_mag, dtype=torch.bool)
    keep_pairs.scatter_(-1, pair_mag.topk(2, dim=-1).indices, True)
    kept = torch.where(
        keep_pairs.unsqueeze(-1), g_codes, torch.zeros_like(g_codes)
    )
    return kept.view_as(codes)
'''

_ORACLE_MOE_OFFLOAD = r'''
def _ternary_quantize_master(master: torch.Tensor, fmt=None) -> tuple[torch.Tensor, float | torch.Tensor]:
    """absmean ternary quantization — the TernaryLinear/_vectorized_ternary_ste
    convention: alpha = mean(|W|), t = round(W/alpha).clamp(-1, 1).

    ``fmt`` (mesh.model.row_scales.QuantizerFormat) makes the format explicit
    at the call sites that must agree across boxes, relays (genesis recreated
    from the seed) and export hosts; ``None`` reads the sealed env. Under the
    row format: one fp16-canonical scale per output row (a 1-D input is one
    row) and, with ternary_24, the pair projection at that row scale."""
    w = master.float()
    if fmt is None:
        from mesh.model.row_scales import QuantizerFormat
        fmt = QuantizerFormat.sealed()
    if fmt.row_scales:
        rows = w if w.ndim == 2 else w.reshape(1, -1)
        alpha = rows.abs().mean(-1).clamp_min(1e-5).half().float()
        t = (rows / alpha[:, None]).round().clamp(-1, 1).to(torch.int8)
        if fmt.ternary_24:
            from mesh.model.federated_relora import _enforce_ternary_24
            t = _enforce_ternary_24(t, rows, alpha=alpha)
        return t.reshape(w.shape), alpha
    alpha = float(w.abs().mean().clamp(min=1e-5))
    t = torch.round(w / alpha).clamp_(-1, 1).to(torch.int8)
    return t, alpha
'''

# Each copied function resolves other copied helpers in its isolated namespace.
_oracle = dict(vars(fr))
exec(_ORACLE_FEDERATED_RELORA, _oracle)
_grouped_oracle = dict(vars(grouped))
exec(_ORACLE_MOE_GROUPED, _grouped_oracle)
_offload_oracle = {"torch": torch}
exec(_ORACLE_MOE_OFFLOAD, _offload_oracle)


@pytest.fixture(autouse=True)
def experiment_env(monkeypatch):
    monkeypatch.setenv("MESH_TERNARY_24", "1")
    monkeypatch.setenv("MESH_TERNARY_24_WIRE", "0")
    monkeypatch.delenv("MESH_TERNARY_24_PATTERN", raising=False)
    monkeypatch.delenv("MESH_TERNARY_ROW_SCALES", raising=False)


def project(master, alpha, pattern, h=0, previous=None):
    a = alpha[:, None] if isinstance(alpha, torch.Tensor) and alpha.numel() > 1 else alpha
    code = (master / a).round().clamp(-1, 1).to(torch.int8)
    return fr._project_ternary_pattern(code, master, alpha=alpha,
        previous_codes=previous, hysteresis=h, pattern=pattern)


def fold(master, alpha, h=0, previous=None, fn=fr.requantize_masters):
    return fn([master], [alpha], scale_policy="frozen", scale_ema=.99,
        scale_update_every=1, fold_number=1, permit_scale_update=False,
        ternary_24=True, previous_codes=previous, hysteresis=h)


def legal(code, pattern):
    assert set(code.unique().tolist()) <= {-1, 0, 1}
    if pattern == "elem4":
        assert (code.reshape(-1, 4).ne(0).sum(-1) <= 2).all()
    if pattern == "elem4t":
        out, width = code.shape[-2:]
        blocks = code.reshape(-1, out // 4, 4, width // 4, 4).permute(0, 1, 3, 2, 4)
        assert (blocks.ne(0).sum(-1) <= 2).all()
        assert (blocks.ne(0).sum(-2) <= 2).all()


@pytest.mark.parametrize("pattern", ["elem4", "elem4t", "none"])
@pytest.mark.parametrize("shape", [(64, 96), (96, 64), (2, 8, 12)])
@pytest.mark.parametrize("row_alpha", [False, True])
@pytest.mark.parametrize("h", [0, .0625, .5])
@pytest.mark.parametrize("with_previous", [False, True])
def test_legality(pattern, shape, row_alpha, h, with_previous):
    rng = torch.Generator().manual_seed(24)
    master = torch.randn(shape, generator=rng)
    alpha = torch.rand(shape[:-1], generator=rng).flatten() + .5 if row_alpha else .8
    # The helper accepts a scale for every output row in a matrix stack.
    a = alpha.reshape(*shape[:-1], 1) if row_alpha else alpha
    code = (master / a).round().clamp(-1, 1).to(torch.int8)
    previous = torch.randint(-1, 2, shape, generator=rng, dtype=torch.int8) if with_previous else None
    result = fr._project_ternary_pattern(code, master, alpha=alpha,
        previous_codes=previous, hysteresis=h, pattern=pattern)
    legal(result, pattern)
    assert torch.equal(result[result != 0], master.sign().to(torch.int8)[result != 0])
    if h == 0:
        assert not ((result != 0) & (code == 0)).any()
        if pattern == "none":
            assert torch.equal(result, code)


# Independent enumeration of ALL legal <=2 row/column masks, not the
# implementation's 90 regular masks. 7,343 masks, computed once on CPU.
_LEGAL_MASKS = torch.tensor([
    bits for bits in itertools.product((0, 1), repeat=16)
    if all(sum(bits[r*4:r*4+4]) <= 2 for r in range(4))
    and all(sum(bits[c::4]) <= 2 for c in range(4))
], dtype=torch.float64)
_REGULAR_MASKS = _LEGAL_MASKS[
    (_LEGAL_MASKS.reshape(-1, 4, 4).sum(-1) == 2).all(-1)
    & (_LEGAL_MASKS.reshape(-1, 4, 4).sum(-2) == 2).all(-1)
]


@pytest.mark.parametrize("pattern", ["elem4", "elem4t"])
@pytest.mark.parametrize("h", [0, .0625, .5])
@pytest.mark.parametrize("row_alpha", [False, True])
def test_optimality(pattern, h, row_alpha):
    rng = torch.Generator().manual_seed(42)
    master = torch.randn(4, 4, generator=rng)
    alpha = torch.tensor([.5, .75, 1., 1.25]) if row_alpha else .75
    a = alpha[:, None].double() if row_alpha else alpha
    previous = torch.randint(-1, 2, (4, 4), generator=rng, dtype=torch.int8)
    rounded = (master / a).round().clamp(-1, 1).to(torch.int8)
    incumbent = previous.ne(0) if h > 0 else torch.zeros_like(previous, dtype=torch.bool)
    candidate = torch.where(incumbent, master.double().abs() >= a*(1-h)/2, rounded.ne(0))
    scores = 2*a*master.double().abs() - a*a + h*a*a*incumbent
    v = torch.where(candidate, scores, 0)
    result = project(master, alpha, pattern, h, previous)
    actual = (v * result.ne(0)).sum()
    if pattern == "elem4t":
        # Exact optimum over ALL legal <=2 row/column masks.
        assert len(_REGULAR_MASKS) == 90
        optimum = (_LEGAL_MASKS @ v.flatten()).max()
    else:
        masks = torch.tensor([b for b in itertools.product((0, 1), repeat=4) if sum(b) <= 2], dtype=torch.float64)
        optimum = (v @ masks.T).max(-1).values.sum()
    torch.testing.assert_close(actual, optimum, rtol=0, atol=1e-12)


@pytest.mark.parametrize("pattern", ["elem4", "elem4t", "none"])
@pytest.mark.parametrize("h", [0, .0625])
@pytest.mark.parametrize("row_alpha", [False, True])
def test_idempotence(monkeypatch, pattern, h, row_alpha):
    monkeypatch.setenv("MESH_TERNARY_24_PATTERN", pattern)
    rng = torch.Generator().manual_seed(7)
    master = torch.randn(8, 12, generator=rng)
    alpha = torch.full((8,), .75) if row_alpha else .75
    first = project(master, alpha, pattern, h)
    a = alpha[:, None] if row_alpha else alpha
    near = first.float()*a + .01*torch.randn(master.shape, generator=rng)
    assert torch.equal(project(near, alpha, pattern, h, first), first)
    first_fold, scales, _ = fold(master, alpha, h)
    second_fold, _, _ = fold(master, scales[0], h, first_fold[0])
    assert torch.equal(first_fold[0], second_fold[0])


@pytest.mark.parametrize("pattern", ["elem4", "elem4t", "none"])
def test_incumbent_stay_and_ties(pattern):
    master = torch.zeros(4, 4)
    master[0, :2] = .48
    previous = torch.zeros_like(master, dtype=torch.int8)
    previous[0, 0] = 1
    result = project(master, 1., pattern, .0625, previous)
    assert result[0, 0] == 1
    assert result[0, 1] == 0
    if pattern == "elem4":
        master.fill_(1.)
        previous.zero_(); previous[:, 3] = 1
        # Equal scores without hysteresis choose lower indices.
        assert torch.equal(project(master, 1., pattern), torch.tensor([[1, 1, 0, 0]]).expand(4, -1))
        # A true score tie still prefers the incumbent over lower indices.
        master[:, 3] = .96875
        assert torch.equal(project(master, 1., pattern, .0625, previous), torch.tensor([[1, 0, 0, 1]]).expand(4, -1))
    if pattern == "elem4t":
        result = project(torch.ones(4, 4), 1., pattern)
        # All-equal scores: deterministic first maximum (ascending mask integer order), a 2-regular mask.
        assert torch.equal(result, project(torch.ones(4, 4), 1., pattern))
        assert (result.sum(0) == 2).all() and (result.sum(1) == 2).all()


@pytest.mark.parametrize("flag", [None, "", "pair8"])
@pytest.mark.parametrize("h", [0, .0625, .5])
@pytest.mark.parametrize("row_alpha", [False, True])
def test_pair8_verbatim_parity(monkeypatch, flag, h, row_alpha):
    if flag is not None:
        monkeypatch.setenv("MESH_TERNARY_24_PATTERN", flag)
    master = torch.randn(8, 16, generator=torch.Generator().manual_seed(123))
    alpha = torch.linspace(.5, 1., 8) if row_alpha else .75
    previous = torch.randint(-1, 2, master.shape, generator=torch.Generator().manual_seed(12), dtype=torch.int8)
    got = fold(master, alpha, h, previous)
    expected = fold(master, alpha, h, previous, _oracle["requantize_masters"])
    assert torch.equal(got[0][0], expected[0][0])
    assert got[2] == expected[2]
    a = alpha[:, None] if row_alpha else alpha
    code = (master / a).round().clamp(-1, 1).to(torch.int8)
    assert torch.equal(fr._enforce_ternary_24(code, master, alpha=alpha, hysteresis=h, previous_codes=previous),
        _oracle["_enforce_ternary_24"](code, master, alpha=alpha, hysteresis=h, previous_codes=previous))
    assert torch.equal(grouped._enforce_ternary_24(code, master), _grouped_oracle["_enforce_ternary_24"](code, master))
    fmt = QuantizerFormat(row_scales=row_alpha, ternary_24=True)
    actual = _ternary_quantize_master(master, fmt)
    with monkeypatch.context() as patch:
        patch.setattr(fr, "_enforce_ternary_24", _oracle["_enforce_ternary_24"])
        expected = _offload_oracle["_ternary_quantize_master"](master, fmt)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(torch.as_tensor(actual[1]), torch.as_tensor(expected[1]))


@pytest.mark.parametrize("pattern", ["elem4", "elem4t", "none"])
@pytest.mark.parametrize("row_scales", [False, True])
def test_dispatch_and_sealed_format(monkeypatch, pattern, row_scales):
    monkeypatch.setenv("MESH_TERNARY_24_PATTERN", pattern)
    monkeypatch.setenv("MESH_TERNARY_ROW_SCALES", str(int(row_scales)))
    fmt = QuantizerFormat.sealed()
    assert fmt.ternary_24_pattern == pattern
    master = torch.randn(8, 16, generator=torch.Generator().manual_seed(4))
    # Explicit format remains authoritative if the env subsequently changes.
    monkeypatch.setenv("MESH_TERNARY_24_PATTERN", "pair8")
    result, alpha = _ternary_quantize_master(master, fmt)
    assert torch.equal(result, project(master, alpha, pattern))
    monkeypatch.setenv("MESH_TERNARY_24_PATTERN", pattern)
    raw = master.sign().to(torch.int8)
    expected = fr._project_ternary_pattern(raw, master, alpha=None, previous_codes=None, hysteresis=0, pattern=pattern)
    assert torch.equal(fr._enforce_ternary_24(raw, master), expected)
    assert torch.equal(grouped._enforce_ternary_24(raw, master), expected)
    assert torch.equal(fold(master, alpha)[0][0], project(master, alpha, pattern))


def test_fail_closed(monkeypatch):
    master = torch.ones(4, 8)
    code = master.to(torch.int8)
    monkeypatch.setenv("MESH_TERNARY_24_PATTERN", "bogus")
    with pytest.raises(ValueError, match="MESH_TERNARY_24_PATTERN"):
        fr._ternary_24_pattern()
    monkeypatch.setenv("MESH_TERNARY_24", "0")
    assert fr._ternary_24_pattern() == "pair8"
    monkeypatch.setenv("MESH_TERNARY_24", "1")
    monkeypatch.setenv("MESH_TERNARY_24_PATTERN", "elem4")
    monkeypatch.setenv("MESH_TERNARY_24_WIRE", "1")
    with pytest.raises(ValueError, match="MESH_TERNARY_24_WIRE"):
        fr.FederatedReLoRACoordinator._t24_wire_enabled()
    monkeypatch.setenv("MESH_TERNARY_24_WIRE", "0")
    with pytest.raises(ValueError, match="MESH_TERNARY_24_PATTERN"):
        decay_nonkept_pairs(master, code, .01)
    decay_nonkept_pairs(master, code, 0)
    for shape in [(3, 8), (8, 3), (16,), (2, 3, 8)]:
        with pytest.raises(ValueError, match="elem4t"):
            project(torch.ones(shape), 1., "elem4t")


def test_pair8_seal_overrides_environment(monkeypatch):
    master = torch.randn(8, 16, generator=torch.Generator().manual_seed(31))
    fmt = QuantizerFormat(row_scales=True, ternary_24=True)
    expected = _ternary_quantize_master(master, fmt)
    monkeypatch.setenv("MESH_TERNARY_24_PATTERN", "elem4")
    actual = _ternary_quantize_master(master, fmt)
    assert torch.equal(actual[0], expected[0])


def test_disabled_experiment_ignores_selector(monkeypatch):
    monkeypatch.setenv("MESH_TERNARY_24", "0")
    monkeypatch.setenv("MESH_TERNARY_24_PATTERN", "invalid")
    monkeypatch.setenv("MESH_TERNARY_24_WIRE", "1")
    assert QuantizerFormat.sealed() == QuantizerFormat()
    assert not fr.FederatedReLoRACoordinator._t24_wire_enabled()
    master = torch.ones(4, 8)
    result, _, _ = fr.requantize_masters([master], [1.], scale_policy="frozen",
        scale_ema=.99, scale_update_every=1, fold_number=1,
        permit_scale_update=False, ternary_24=False)
    assert torch.equal(result[0], master.to(torch.int8))


def test_unsupported_batched_path_fails_closed(monkeypatch):
    from mesh.model.moe_offload import requantize_masters_batched
    monkeypatch.setenv("MESH_TERNARY_24_PATTERN", "elem4")
    with pytest.raises(ValueError, match="MESH_TERNARY_24_PATTERN"):
        requantize_masters_batched(None, [])


def test_elem4t_general_optimum_counterexample():
    """The 90 2-regular masks are not enough: the best legal mask below cannot be
    extended to a regular one. The projection searches the 186 maximal legal masks
    and must reach the global optimum here."""
    from mesh.model.federated_relora import _elem4t_maximal_masks
    assert _elem4t_maximal_masks().shape == (186, 16)
    master = torch.randn(4, 4, generator=torch.Generator().manual_seed(42))
    scores = torch.where(master.abs() > .375, 1.5*master.double().abs() - .75**2, 0)
    result = project(master, .75, "elem4t")
    got = (scores*result.ne(0)).sum()
    general_score = (_LEGAL_MASKS @ scores.flatten()).max()
    regular_score = (_REGULAR_MASKS @ scores.flatten()).max()
    assert general_score > regular_score
    torch.testing.assert_close(got, general_score, rtol=0, atol=1e-12)
    best = _LEGAL_MASKS[(_LEGAL_MASKS @ scores.flatten()).argmax()].reshape(4, 4)
    assert torch.equal(best, torch.tensor([
        [1, 0, 0, 1], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 0]
    ], dtype=torch.float64))


@pytest.mark.parametrize("pattern", ["elem4", "elem4t", "none"])
def test_no_previous_means_no_incumbency(pattern):
    master = torch.randn(8, 16, generator=torch.Generator().manual_seed(10))
    assert torch.equal(project(master, .75, pattern, .5), project(master, .75, pattern, 0))


@pytest.mark.parametrize("pattern", ["elem4", "elem4t"])
def test_mask_only_ignores_incumbency(pattern):
    master = torch.randn(4, 4, generator=torch.Generator().manual_seed(10))
    code = master.sign().to(torch.int8)
    code[0, 0] = 0
    previous = torch.ones_like(code)
    result = fr._project_ternary_pattern(code, master, alpha=None,
        previous_codes=previous, hysteresis=.5, pattern=pattern)
    legal(result, pattern)
    assert not ((result != 0) & (code == 0)).any()
    score = master.double().abs() * code.ne(0)
    actual = (score * result.ne(0)).sum()
    if pattern == "elem4":
        expected = score.topk(2, dim=-1).values.sum()
    else:
        expected = (_REGULAR_MASKS @ score.flatten()).max()
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)
