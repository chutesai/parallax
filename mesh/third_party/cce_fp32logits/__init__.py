"""Cut Cross Entropy 25.9.3 with its bf16 logit downcasts removed (``MESH_LM_LOSS_BACKEND=cce_fp32logits``).

``cce.py``, ``cce_backward.py`` and ``cce_lse_forward.py`` are copies of the upstream files (PATCH.md lists the
changed lines, UPSTREAM.json the sha256 of every original and copy). Everything else -- autotune configs, triton
helpers, ``utils``, ``vocab_parallel``, ``constants`` -- is imported from the INSTALLED upstream package, which must be
the version the patch was made against; importing this package refuses any other. Nothing here patches, shadows or
modifies the installed package: the stock ``cce`` backend keeps calling it unchanged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cut_cross_entropy as _upstream

UPSTREAM_VERSION = "25.9.3"

if getattr(_upstream, "__version__", None) != UPSTREAM_VERSION:
    raise ImportError(
        f"cce_fp32logits is patched against cut_cross_entropy {UPSTREAM_VERSION}; "
        f"installed {getattr(_upstream, '__version__', None)!r}"
    )


def _verify_sources() -> None:
    """The process that runs the kernels re-checks them against UPSTREAM.json before importing any (the launch
    preflight pins the same files and this file independently, in its own process)."""
    here = Path(__file__).resolve().parent
    files = json.loads((here / "UPSTREAM.json").read_text())["files"]
    wrong = sorted(
        name for name, rec in files.items()
        if name.endswith(".py") and hashlib.sha256((here / name).read_bytes()).hexdigest() != rec["sha256"]
    )
    if wrong:
        raise ImportError(f"cce_fp32logits sources differ from UPSTREAM.json: {wrong}")


_verify_sources()


def linear_cross_entropy(
    e,
    c,
    targets,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    return_lse: bool = False,
    filter_eps: float | str | None = "auto",
    accum_e_fp32: bool = False,
    accum_c_fp32: bool = False,
    filter_e_grad: bool = True,
    filter_c_grad: bool = True,
):
    """Upstream ``cut_cross_entropy.linear_cross_entropy(impl="cce")`` over the patched kernels.

    Same argument handling as upstream for the arguments mesh uses (no bias, softcap, shift or vocab parallelism):
    DTensor inputs refused, ``c`` materialized and cast to ``e``'s dtype, then ``cce_linear_cross_entropy``.
    """
    import torch.distributed.tensor
    from cut_cross_entropy.utils import maybe_type_as, to_full_tensor

    from mesh.third_party.cce_fp32logits.cce import cce_linear_cross_entropy

    for name, value in (("e", e), ("targets", targets)):
        if isinstance(value, torch.distributed.tensor.DTensor):
            raise ValueError(f"Received {name} as a torch.distributed.tensor.DTensor. This is not supported. ")
    c = maybe_type_as(to_full_tensor(c), e)
    loss, lse = cce_linear_cross_entropy(
        e,
        c,
        targets,
        None,
        ignore_index,
        None,
        reduction,
        0,
        return_lse=return_lse,
        filter_eps=filter_eps,
        accum_e_fp32=accum_e_fp32,
        accum_c_fp32=accum_c_fp32,
        filter_e_grad=filter_e_grad,
        filter_c_grad=filter_c_grad,
    )
    if return_lse:
        assert lse is not None
        return loss, lse
    return loss
