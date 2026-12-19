# cce_fp32logits patch

Upstream: `cut_cross_entropy` 25.9.3, apple/ml-cross-entropy commit `b7a02791b234e187b524fb1dba6a812d521b203a`
(the fleet's `/opt/parallax/ml-cross-entropy`; 24-file source digest `4b830d49...cc97a`). Per-file sha256 of the
originals and the copies: `UPSTREAM.json`. License: `LICENSE` (verbatim).

Changed lines, each replaced by a one-line comment:

- `cce_lse_forward.py:90`  `accum = accum.cast(E.dtype.element_ty, fp_downcast_rounding="rtne")`
- `cce_backward.py:182`    `accum = accum.cast(E.dtype.element_ty, fp_downcast_rounding="rtne")`
- `cce.py:8-9`             `from cut_cross_entropy.cce_{backward,lse_forward} import ...` now name this package

Under bf16 autocast those casts round every fp32 logit to bf16 before the LSE, the target logit and the softmax
gradient (spacing 0.5 at |logit| 64-128, 1-2 at 128-512). Without them the logits stay in the fp32 dot accumulator;
the later `accum.cast(tl.float32)` and `logits.cast(tl.float32)` become no-ops. The softmax-gradient cast
`d_accum.cast(E.dtype.element_ty)` (`cce_backward.py:257`) is kept: it is the bf16 operand of the dE/dC tensor-core
dots, not a logit.

The third upstream logit downcast, `indexed_dot.py:78`, is not vendored: `_indexed_neg_dot_forward_kernel` has no
caller in 25.9.3 (the LSE forward kernel stores the target logit itself).

Everything else (autotune configs, `tl_utils`, `utils`, `vocab_parallel`, `constants`) is imported from the installed
upstream package, which must be exactly 25.9.3 (`__init__.py` refuses another version; the launch preflight pins
the installed package's source digest and these files' sha256).
