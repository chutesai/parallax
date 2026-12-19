#!/usr/bin/env python3
"""What an expert owner's folds give on this host under the sealed fixed-order fold arithmetic, fold by fold.

usage: det_expert_probe.py <out.json> [evidence codec: bf16 (default) | hq4]

The gate's expert case (scripts/det_gate.py expert_version: the kit's real owner, 19 folds, evidence from
SHAKE-256 streams), with the state checksum after every fold, the scales, and separately the pieces a fold
is made of on fixed inputs: the low-rank product (one BLAS call), the fixed-order clip norm and scale mean.
"""
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("det_gate", ROOT / "scripts" / "det_gate.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


def pieces() -> dict:
    from mesh.runtime import expert_owner_host_merge as M
    from mesh.runtime.trunk_syncer.merge import f64_sum

    out = {}
    for inter, d_in, rank in ((96, 32, 8), (512, 512, 8), (512, 512, 32), (2048, 1024, 16)):
        b = G.DV.vec(f"probe b {inter} {d_in} {rank}", inter * rank, 0.5).reshape(1, inter, rank)
        a = G.DV.vec(f"probe a {inter} {d_in} {rank}", rank * d_in, 0.5).reshape(1, rank, d_in)
        prod = torch.bmm(b, a)
        ordered = torch.zeros(1, inter, d_in)
        for k in range(rank):
            ordered.add_(b[:, :, k:k + 1] * a[:, k:k + 1, :])
        out[f"{inter}x{d_in}r{rank}"] = {
            "bmm_sha256": G.DV.tensor_sha(prod), "rank_ordered_sha256": G.DV.tensor_sha(ordered),
            "bmm_equals_rank_ordered": bool(torch.equal(prod, ordered)),
            "elements_where_bmm_differs_from_rank_ordered": int((prod != ordered).sum()),
            "fixed_norm_of_rank_ordered": float(M._row_norm(ordered, 1)[0]).hex(),
            "fixed_mean_abs_of_rank_ordered": float(np.float32(f64_sum(ordered.abs()) / float(ordered.numel()))).hex(),
        }
    return out


CODEC = sys.argv[2] if len(sys.argv) > 2 else "bf16"     # the learners' evidence codec: bf16 (a conversion) or hq4


def main(out_path):
    import dataclasses

    import pytest

    import tests.runtime.test_expert_owner_host_check_differential as D
    from mesh.runtime import expert_owner_host_merge as M

    doc = {"machine": platform.machine(), "torch": torch.__version__, "numpy": np.__version__, "evidence_codec": CODEC,
           "pieces": pieces(), "cases": {}}
    for name, seed, shape in (("small", 1, None), ("large", 101, (512, 512))):
        real_install, real_randn = M.install, torch.randn
        mp = pytest.MonkeyPatch()
        try:
            mp.setattr(M, "install", lambda coord, **kw: real_install(coord, lean=True, arithmetic=1))
            mp.setattr(D, "library_norm_lanes", lambda: 4)
            mp.setattr(D, "library_mean_lanes", lambda: 4)
            mp.setattr(torch, "randn", G._shake_normal([0]))
            real_profile = D.scale_1k_expert_lane_config
            mp.setattr(D, "scale_1k_expert_lane_config", lambda **kw: real_profile(**{**kw, "evidence_codec": CODEC}))
            out = D.run_case(mp, seed, "stream", shape=shape, threads=1)
        finally:
            mp.undo()
            torch.randn = real_randn
        sp = dataclasses.replace(out["spec"], fold_arithmetic=1, clip_norm_lanes=0, scale_mean_lanes=0, scale_mean_threads=1)
        res = out["fold_by_fold"](sp)
        doc["cases"][name] = {
            "checksums": [str(c) for c in out["kit_checksums"]],
            "scales": [[float(a).hex() for a in s] for s in out["kit_scales"]],
            "contributors_per_fold": out["contributors_per_fold"],
            "check_folds_with_other_masters": res["folds_with_other_masters"],
            "check_folds_with_other_parameters": res["folds_with_other_parameters"],
            "check_folds_with_other_scales": res["folds_with_other_scales"],
        }
    json.dump(doc, open(out_path, "w"), indent=1, sort_keys=True)
    print(json.dumps({"machine": doc["machine"], "torch": doc["torch"],
                      "pieces": {k: (v["bmm_equals_rank_ordered"], v["bmm_sha256"][:12]) for k, v in doc["pieces"].items()},
                      "first_checksums": {k: v["checksums"][:3] for k, v in doc["cases"].items()}}))


main(sys.argv[1])
