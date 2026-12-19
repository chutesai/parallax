"""Cap-enforcing stage mix schedule, Merkle-sealed manifests, and seam-safe ordering.

Reads canonical ``canon_blocks:1`` member ``index.json`` files (read-only), enforces
per-member repetition caps and esoteric/minds work-budget rules from
``ops/data/corpus10t/canon/assembler.py`` (``DEFAULT_REPETITION``) and
``mixplan_alloc.py``, never spills absent members onto siblings beyond caps, seals
Merkle commitments (``files_merkle_root`` and optional ``blocks_merkle_root``) into
``dataserve_manifest:2`` signed with ``mesh.data.canon_trust``, and provides seam-safe
Feistel epoch ordering.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mesh.data.canon_trust import (
    CANON_TOKENIZER,
    PRODUCTION_EOS,
    PRODUCTION_SEQ_LEN,
    PRODUCTION_TOKENIZER,
    PRODUCTION_VOCAB,
    TOKENIZER_SHA256_HEX,
    MerkleTree,
    block_leaf_hash,
    canonical_json_bytes,
    compute_manifest_merkle_root,
    file_entry_leaf_hash,
    manifest_body_digest,
    sign_canon_manifest,
)

__all__ = [
    "MANIFEST_FORMAT",
    "PRODUCTION_TOKENIZER",
    "CANON_TOKENIZER",
    "PRODUCTION_VOCAB",
    "PRODUCTION_EOS",
    "PRODUCTION_SEQ_LEN",
    "TOKENIZER_SHA256_HEX",
    "WEIGHT_SCALE",
    "DEFAULT_REPETITION",
    "S1_ADMITTED_STAGE_TOKENS",
    "SEALED_CORPUS_FACTS",
    "S1_DOMAIN_TARGETS",
    "STAGE_DOMAIN_TARGETS",
    "DEFAULT_STAGE_TOKENS",
    "ENTRY_WIRE_V2_DTYPE",
    "classify_member",
    "lookup_cap",
    "is_cap_exempt",
    "lookup_work_budget_run_epochs",
    "feistel_perm",
    "feistel_inv",
    "seam_safe_epoch_block",
    "in_block_doc_rotation",
    "canonical_json_bytes",
    "manifest_digest",
    "verify_manifest",
    "compute_member_file_merkle",
    "compute_sidecar_block_merkle",
    "replan_remaining_weights",
    "build_stage_manifest",
    "build_multi_stage_plan",
    "build_s1_manifest",
    "admit_members",
]

MANIFEST_FORMAT = "dataserve_manifest:2"
WEIGHT_SCALE = 10**9

# Shared CNBK v2 entry dtype (48 bytes/entry, 8-byte aligned), carrying all canon sidecar metadata.
ENTRY_WIRE_V2_DTYPE = np.dtype(
    [
        ("gid", "<u8"),
        ("family", "<u8"),
        ("off", "<u4"),
        ("len", "<u4"),
        ("chunk", "<u4"),
        ("nchunks", "<u4"),
        ("mult", "<u4"),
        ("label", "<u4"),
        ("eos", "u1"),
        ("pad0", "u1"),
        ("flags", "<u2"),
        ("reserved", "<u4"),
    ]
)

# Import canonical repetition / cap / work-budget table directly from ops/data/corpus10t/canon/assembler.py
# so serving caps never drift from the corpus assembler.
try:
    from ops.data.corpus10t.canon.assembler import (
        DEFAULT_REPETITION as _ASSEMBLER_REPETITION,
        lookup as _assembler_lookup,
    )
    DEFAULT_REPETITION: dict[str, Any] = _ASSEMBLER_REPETITION
except Exception:  # pragma: no cover - stripped runtime without ops/
    DEFAULT_REPETITION = {
        "caps": {
            "pool_v14": [1, 2], "pool_v15": [1, 2], "stackv3_hyg": [1, 2], "pd_news": [1, 2],
            "ew_sel": [2, 3], "pool_v16": [2, 3], "pool_v17": [2, 3], "pool_v18": [2, 3], "finepdfs_sel": [2, 3],
            "d3_ocr_*": [2, 3], "pd_english_pd": [2, 3], "pd_cp_pre1929": [2, 3], "pd_cp_loc": [2, 3],
            "pd_cp_bhl": [2, 3], "cp_caselaw": [2, 3], "cl_opinions": [2, 3], "patents_sel": [2, 3], "ao3_sel": [2, 3],
            "cosmo_v2": [2, 3], "ultra_l3": [2, 3],
            "cp_ubuntu_irc": [2, 2], "nemo_code": [2, 2], "reasoning_*": [2, 2],
            "d3_cc_*": [3, 3], "fwhq_sel": [3, 3], "ufw_*": [3, 3], "dclm_sel": [3, 3], "ultra_l2": [3, 3],
            "pmc_oa": [3, 3], "govpdf_*": [3, 3], "cp_youtube": [3, 3], "cp_uk_hansard": [3, 3], "royalroad_sel": [3, 3],
            "flan": [3, 3], "dolmino_*": [3, 3], "nemo_math": [3, 3], "nemo_science": [3, 3],
            "d3_stack_00": [4, 4], "pes2o": [4, 4], "arxiv": [4, 4], "cp_stackexchange": [4, 4],
            "pd_cp_gutenberg": [4, 4], "cp_doab": [4, 4], "tb_*": [4, 4], "infimm_sel": [4, 4],
            "d3_math_00": [4, 4], "math_megamath_web": [4, 4], "owm": [4, 4], "algstack": [4, 4], "d3_wiki_00": [4, 4],
            "finewiki_en": [4, 4], "cp_wikimedia": [4, 4], "math_formal*": [4, 4], "math_informal_proofs": [4, 4],
            "finemath3p": [4, 4], "physics_texts": [4, 4],
            "minds_*": [4, 4], "comedy": [4, 4],
            "pd_cc_uspdbooks": [2, 3], "cp_usgpo": [2, 2], "cp_regulations": [2, 2], "legal_greatnorth": [2, 2],
            "legal_locus": [2, 2],
        },
        "default_cap": [4, 4],
        "cap_exempt": ["eso_*"],
        "droppable": ["eso_modern", "eso_nc", "minds_modern", "minds_nc"],
        "work_budgets": {
            "eso_*": {
                "targets": {
                    "S": {"2.5T": 6, "5T": 9, "10T": 12},
                    "F": {"2.5T": 6, "5T": 9, "10T": 12},
                    "A": {"2.5T": 1.5, "5T": 2, "10T": 3},
                    "B": {"2.5T": 1, "5T": 1, "10T": 1},
                    "modern": {"2.5T": 1, "5T": 1.5, "10T": 2},
                },
            },
            "minds_*": {
                "targets": {
                    "S": {"2.5T": 4, "5T": 4, "10T": 4},
                    "A": {"2.5T": 2, "5T": 3, "10T": 4},
                    "B": {"2.5T": 1, "5T": 1, "10T": 1},
                },
            },
        },
    }

    def _assembler_lookup(table: dict[str, Any], name: str, default: Any = None) -> Any:
        best = None
        for pat, v in table.items():
            matched = name.startswith(pat[:-1]) if pat.endswith("*") else name == pat
            if matched and (best is None or len(pat) > len(best[0])):
                best = (pat, v)
        return best[1] if best else default


# Stage domain target fractions from DATA_MIX_PLAN.md / mixplan_alloc.py DOMAIN_W.
STAGE_DOMAIN_TARGETS: dict[str, dict[str, float]] = {
    "S1": {
        "web": 0.550,
        "code": 0.180,
        "math": 0.050,
        "science": 0.090,
        "books": 0.060,
        "knowledge": 0.030,
        "legal": 0.020,
        "dialogue": 0.005,
        "instruction": 0.007,
        "reasoning": 0.008,
        "midtrain": 0.000,
    },
    "S2": {
        "web": 0.380,
        "code": 0.200,
        "math": 0.100,
        "science": 0.100,
        "books": 0.060,
        "knowledge": 0.050,
        "legal": 0.015,
        "dialogue": 0.005,
        "midtrain": 0.020,
        "instruction": 0.025,
        "reasoning": 0.045,
    },
    "S3a": {
        "web": 0.200,
        "code": 0.170,
        "math": 0.170,
        "science": 0.080,
        "books": 0.050,
        "knowledge": 0.070,
        "legal": 0.005,
        "dialogue": 0.005,
        "midtrain": 0.060,
        "instruction": 0.060,
        "reasoning": 0.130,
    },
    "S3b": {
        "web": 0.140,
        "code": 0.140,
        "math": 0.070,
        "science": 0.140,
        "books": 0.210,
        "knowledge": 0.040,
        "legal": 0.010,
        "dialogue": 0.000,
        "midtrain": 0.030,
        "instruction": 0.040,
        "reasoning": 0.180,
    },
}
S1_DOMAIN_TARGETS: dict[str, float] = STAGE_DOMAIN_TARGETS["S1"]

# Default token lengths per stage for standard budget points (matching DATA_MIX_PLAN / assembler.py).
DEFAULT_STAGE_TOKENS: dict[str, dict[str, int]] = {
    "2.5T": {"S1": 1_000_000_000_000, "S2": 1_000_000_000_000, "S3a": 350_000_000_000, "S3b": 150_000_000_000},
    "5T": {"S1": 2_000_000_000_000, "S2": 2_000_000_000_000, "S3a": 700_000_000_000, "S3b": 300_000_000_000},
    "7T": {"S1": 3_000_000_000_000, "S2": 2_600_000_000_000, "S3a": 980_000_000_000, "S3b": 420_000_000_000},
    "10T": {"S1": 4_000_000_000_000, "S2": 4_000_000_000_000, "S3a": 1_400_000_000_000, "S3b": 600_000_000_000},
}

# Member -> default tier in DEFAULT_REPETITION["work_budgets"] when per-doc labels are not expanded.
_WORK_BUDGET_DEFAULT_TIER: dict[str, str] = {
    "eso_s": "S",
    "eso_fav": "F",
    "eso_a": "A",
    "eso_b": "B",
    "eso_mt": "B",
    "eso_modern": "modern",
    "eso_nc": "B",
    "eso_jiang_yt": "B",
    "minds_s": "S",
    "minds_a": "A",
    "minds_open": "A",
    "minds_b": "B",
    "minds_modern": "B",
    "minds_nc": "B",
}

# Corpus facts for RunObject / S1 schedule (admitted schedule & sealed 2026-12-10 facts).
S1_ADMITTED_STAGE_TOKENS = 2_537_000_000_000
SEALED_CORPUS_FACTS: dict[str, dict[str, Any]] = {
    "stackv3_hyg": {
        "plan_domain": "code",
        "sealed_date": "2026-12-10",
        "docs": 1_538_663_037,
        "tokens": 1_350_000_000_000,
    },
}

# Planned S1-eligible members that may be absent in wave-0 (with nominal planned S1 supply in tokens).
# Quality priors MUST match _MEMBER_POLICY identically (P1-4).
PLANNED_LATE_MEMBERS: dict[str, tuple[str, int, float]] = {
    # member -> (plan_domain, nominal_unique_tokens, s1_quality)
    "stackv3_hyg": ("code", 1_350_000_000_000, 0.45),
    "rsn_short_other": ("reasoning", 74_000_000_000, 1.00),
    "ins_chat_syn": ("instruction", 3_700_000_000, 0.50),
    "ins_chat_real": ("instruction", 75_000_000, 0.50),
    "govpdf_ntrs": ("science", 8_000_000_000, 1.00),
    "govpdf_osti": ("science", 8_000_000_000, 1.00),
}

# Explicit member -> (plan_domain, stage_quality_map, boost=(stratum_frac, factor) | None)
# aligned with mixplan_alloc.py M and memberspec.py.
_MEMBER_POLICY: dict[str, tuple[str, dict[str, float], tuple[float, float] | None]] = {
    # Web + PDFs
    "fwhq_sel": ("web", {"S1": 1.2, "S2": 1.5, "S3a": 1.5, "S3b": 1.0}, None),
    "ufw_l1hq": ("web", {"S1": 1.2, "S2": 1.5, "S3a": 1.2, "S3b": 1.0}, None),
    "ufw_v14_g00": ("web", {"S1": 1.2, "S2": 1.5, "S3a": 1.2, "S3b": 1.0}, None),
    "ufw_v14_g01": ("web", {"S1": 1.2, "S2": 1.5, "S3a": 1.2, "S3b": 1.0}, None),
    "ufw_v14_g02": ("web", {"S1": 1.2, "S2": 1.5, "S3a": 1.2, "S3b": 1.0}, None),
    "ufw_v14_g03": ("web", {"S1": 1.2, "S2": 1.5, "S3a": 1.2, "S3b": 1.0}, None),
    "dclm_sel": ("web", {"S1": 1.2, "S2": 1.5, "S3a": 1.2, "S3b": 1.0}, None),
    "ew_sel": ("web", {"S1": 1.0, "S2": 0.8, "S3a": 0.0, "S3b": 0.0}, None),
    "pool_v18": ("web", {"S1": 0.9, "S2": 0.5, "S3a": 0.0, "S3b": 0.0}, None),
    "pool_v17": ("web", {"S1": 0.9, "S2": 0.5, "S3a": 0.0, "S3b": 0.0}, None),
    "pool_v16": ("web", {"S1": 0.9, "S2": 0.5, "S3a": 0.0, "S3b": 0.0}, None),
    "pool_v15": ("web", {"S1": 0.3, "S2": 0.0, "S3a": 0.0, "S3b": 0.0}, None),
    "pool_v14": ("web", {"S1": 0.3, "S2": 0.0, "S3a": 0.0, "S3b": 0.0}, None),
    "finepdfs_sel": ("web", {"S1": 0.6, "S2": 0.6, "S3a": 0.0, "S3b": 1.0}, None),
    # Code
    "ultra_l2": ("code", {"S1": 1.0, "S2": 1.2, "S3a": 1.0, "S3b": 1.0}, None),
    "d3_stack_00": ("code", {"S1": 1.0, "S2": 1.5, "S3a": 1.5, "S3b": 1.5}, (0.3, 2.0)),
    "stackv3_hyg": ("code", {"S1": 0.45, "S2": 0.15, "S3a": 0.0, "S3b": 0.0}, None),
    "ultra_l3": ("code", {"S1": 0.3, "S2": 1.0, "S3a": 1.5, "S3b": 0.5}, None),
    "nemo_code": ("code", {"S1": 0.5, "S2": 1.0, "S3a": 2.0, "S3b": 0.5}, None),
    "algstack": ("code", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    # Math (D6: synthetic math S3 only)
    "d3_math_00": ("math", {"S1": 1.0, "S2": 1.2, "S3a": 1.5, "S3b": 1.0}, (0.2, 2.0)),
    "math_megamath_web": ("math", {"S1": 1.0, "S2": 1.0, "S3a": 0.8, "S3b": 0.8}, None),
    "owm": ("math", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "infimm_sel": ("math", {"S1": 1.0, "S2": 0.8, "S3a": 0.0, "S3b": 0.0}, None),
    "finemath3p": ("math", {"S1": 1.0, "S2": 1.2, "S3a": 1.5, "S3b": 1.0}, None),
    "math_formal_all": ("math", {"S1": 1.0, "S2": 2.0, "S3a": 3.0, "S3b": 3.0}, None),
    "math_formal": ("math", {"S1": 1.0, "S2": 2.0, "S3a": 3.0, "S3b": 3.0}, None),
    "math_informal_proofs": ("math", {"S1": 1.0, "S2": 2.0, "S3a": 3.0, "S3b": 3.0}, None),
    "nemo_math": ("math", {"S1": 0.0, "S2": 0.0, "S3a": 1.5, "S3b": 1.0}, None),
    "math_formal_oai": ("math", {"S1": 0.0, "S2": 0.0, "S3a": 1.5, "S3b": 1.0}, None),
    # Science
    "d3_ocr_00": ("science", {"S1": 1.0, "S2": 0.8, "S3a": 0.3, "S3b": 1.5}, None),
    "d3_ocr_01": ("science", {"S1": 1.0, "S2": 0.8, "S3a": 0.3, "S3b": 1.5}, None),
    "d3_ocr_02": ("science", {"S1": 1.0, "S2": 0.8, "S3a": 0.3, "S3b": 1.5}, None),
    "pmc_oa": ("science", {"S1": 1.0, "S2": 1.0, "S3a": 0.8, "S3b": 0.5}, None),
    "pes2o": ("science", {"S1": 1.0, "S2": 1.3, "S3a": 1.5, "S3b": 0.3}, None),
    "arxiv": ("science", {"S1": 1.0, "S2": 1.3, "S3a": 1.5, "S3b": 2.0}, (0.46, 1.25)),
    "nemo_science": ("science", {"S1": 0.5, "S2": 1.0, "S3a": 2.0, "S3b": 0.0}, None),
    "physics_texts": ("science", {"S1": 1.0, "S2": 1.3, "S3a": 1.5, "S3b": 1.0}, None),
    "govpdf_ntrs": ("science", {"S1": 1.0, "S2": 1.0, "S3a": 0.8, "S3b": 0.5}, None),
    "govpdf_osti": ("science", {"S1": 1.0, "S2": 1.0, "S3a": 0.8, "S3b": 0.5}, None),
    # Books + Fiction + Esoteric + Minds
    "pd_english_pd": ("books", {"S1": 1.0, "S2": 0.8, "S3a": 0.3, "S3b": 1.5}, None),
    "pd_cp_bhl": ("books", {"S1": 1.0, "S2": 0.8, "S3a": 0.3, "S3b": 1.5}, None),
    "pd_cp_pre1929": ("books", {"S1": 1.0, "S2": 0.8, "S3a": 0.3, "S3b": 1.5}, None),
    "pd_cp_loc": ("books", {"S1": 1.0, "S2": 0.8, "S3a": 0.3, "S3b": 1.5}, None),
    "pd_cp_gutenberg": ("books", {"S1": 1.0, "S2": 1.5, "S3a": 2.0, "S3b": 3.0}, None),
    "cp_doab": ("books", {"S1": 1.0, "S2": 1.5, "S3a": 2.5, "S3b": 2.5}, None),
    "tb_libretexts": ("books", {"S1": 1.0, "S2": 1.5, "S3a": 2.5, "S3b": 2.5}, None),
    "tb_openstax": ("books", {"S1": 1.0, "S2": 1.5, "S3a": 2.5, "S3b": 2.5}, None),
    "tb_pdf": ("books", {"S1": 1.0, "S2": 1.5, "S3a": 2.5, "S3b": 2.5}, None),
    "pd_news": ("books", {"S1": 1.0, "S2": 0.5, "S3a": 0.0, "S3b": 0.0}, None),
    "ao3_sel": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 0.5, "S3b": 1.0}, None),
    "royalroad_sel": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "eso_s": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "eso_a": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "eso_b": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "eso_fav": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "eso_mt": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "eso_modern": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "eso_nc": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "eso_jiang_yt": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "minds_s": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "minds_a": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "minds_b": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "minds_open": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "minds_modern": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "minds_nc": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    # Knowledge
    "finewiki_en": ("knowledge", {"S1": 1.0, "S2": 1.5, "S3a": 2.0, "S3b": 1.0}, None),
    "d3_wiki_00": ("knowledge", {"S1": 1.0, "S2": 1.5, "S3a": 2.0, "S3b": 1.0}, None),
    "cp_wikimedia": ("knowledge", {"S1": 1.0, "S2": 1.5, "S3a": 2.0, "S3b": 1.0}, None),
    "cp_stackexchange": ("knowledge", {"S1": 1.0, "S2": 1.5, "S3a": 1.5, "S3b": 1.0}, None),
    "cosmo_v2": ("knowledge", {"S1": 0.5, "S2": 1.0, "S3a": 1.0, "S3b": 0.3}, None),
    # Legal
    "cl_opinions": ("legal", {"S1": 1.0, "S2": 1.0, "S3a": 0.5, "S3b": 1.5}, None),
    "cp_caselaw": ("legal", {"S1": 1.0, "S2": 1.0, "S3a": 0.5, "S3b": 1.5}, None),
    "patents_sel": ("legal", {"S1": 1.0, "S2": 0.6, "S3a": 0.0, "S3b": 0.0}, None),
    "cp_usgpo": ("legal", {"S1": 1.0, "S2": 1.0, "S3a": 0.5, "S3b": 1.0}, None),
    "cp_regulations": ("legal", {"S1": 1.0, "S2": 1.0, "S3a": 0.5, "S3b": 1.0}, None),
    "legal_locus": ("legal", {"S1": 1.0, "S2": 1.0, "S3a": 0.5, "S3b": 1.0}, None),
    "legal_greatnorth": ("legal", {"S1": 1.0, "S2": 1.0, "S3a": 0.5, "S3b": 1.0}, None),
    # Dialogue
    "cp_youtube": ("dialogue", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "cp_ubuntu_irc": ("dialogue", {"S1": 1.0, "S2": 0.5, "S3a": 0.3, "S3b": 0.3}, None),
    "cp_uk_hansard": ("dialogue", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "comedy": ("books", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    # Reasoning / Instruction / Midtrain
    "rsn_short_other": ("reasoning", {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 0.0}, None),
    "ins_chat_syn": ("instruction", {"S1": 0.5, "S2": 1.0, "S3a": 1.0, "S3b": 0.5}, None),
    "ins_chat_real": ("instruction", {"S1": 0.5, "S2": 1.0, "S3a": 1.0, "S3b": 0.5}, None),
    "dolmino_i1": ("midtrain", {"S1": 0.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "dolmino_i2": ("midtrain", {"S1": 0.0, "S2": 1.0, "S3a": 1.0, "S3b": 1.0}, None),
    "flan": ("instruction", {"S1": 0.0, "S2": 1.0, "S3a": 0.8, "S3b": 0.3}, None),
}


def is_cap_exempt(name: str) -> bool:
    """Return True iff ``name`` matches ``DEFAULT_REPETITION['cap_exempt']`` (e.g. ``eso_*``)."""
    for pat in DEFAULT_REPETITION.get("cap_exempt", ("eso_*",)):
        if pat.endswith("*") and name.startswith(pat[:-1]):
            return True
        if name == pat:
            return True
    return False


def _canonical_budget_point(budget_point: str) -> str:
    bp = str(budget_point or "5T")
    if bp in ("2.5T", "5T", "10T"):
        return bp
    # 7T interpolates conservatively to 5T for work-budget tier targets unless explicitly specified
    return "5T"


def lookup_work_budget_run_epochs(
    name: str,
    *,
    budget_point: str = "5T",
    index_meta: Mapping[str, Any] | None = None,
) -> float | None:
    """Return total per-RUN epochs from ``assembler.py`` ``DEFAULT_REPETITION['work_budgets']``, or None."""
    wb = _assembler_lookup(DEFAULT_REPETITION.get("work_budgets", {}), name, None)
    if wb is None:
        return None
    tier = wb.get("member_tier", {}).get(name)
    if tier is None and index_meta is not None:
        # Match assembler.py: read tier from member index labels if present; unlabelled docs take rate 1.0!
        tier_key = str(wb.get("tier_label", "tier"))
        labels = index_meta.get("labels") or {}
        found_tiers = [str(v[tier_key]) for v in labels.values() if isinstance(v, Mapping) and tier_key in v]
        if found_tiers:
            tier = found_tiers[0]
        else:
            return 1.0
    if tier is None:
        tier = _WORK_BUDGET_DEFAULT_TIER.get(name, "B")
    bp = _canonical_budget_point(budget_point)
    targets = wb.get("targets", {})
    tier_map = targets.get(tier) or targets.get("B") or {}
    val = tier_map.get(bp)
    if val is None:
        return 1.0
    return float(val)


def lookup_cap(name: str, *, relaxed_caps: bool = False) -> float:
    """Return the exact corpus assembler per-document repetition cap for ``name``."""
    pair = _assembler_lookup(DEFAULT_REPETITION["caps"], name, DEFAULT_REPETITION["default_cap"])
    return float(pair[1] if relaxed_caps else pair[0])


def _effective_cap(base_cap: float, boost: tuple[float, float] | None) -> float:
    """Adjust mean-member cap for a boosted stratum so boosted docs never exceed ``base_cap``."""
    if not boost:
        return base_cap
    frac, factor = boost
    return base_cap / (factor / (1.0 + (factor - 1.0) * frac))


def classify_member(
    name: str,
    index_meta: Mapping[str, Any],
    *,
    stage: str = "S1",
    relaxed_caps: bool = False,
    budget_point: str = "5T",
) -> tuple[str, bool, float, float, float, bool]:
    """Return ``(plan_domain, stage_eligible, quality, base_cap, eff_cap, is_work_budget)``."""
    base_cap = lookup_cap(name, relaxed_caps=relaxed_caps)
    wb_run_ep = lookup_work_budget_run_epochs(name, budget_point=budget_point, index_meta=index_meta)
    is_wb = wb_run_ep is not None
    if is_wb and is_cap_exempt(name):
        # Cap-exempt eso_* members take their assembler work-budget run exposure (not clamped to 4.0)
        base_cap = float(wb_run_ep)

    if name in _MEMBER_POLICY:
        dom, q_map, boost = _MEMBER_POLICY[name]
        q = float(q_map.get(stage, 0.0))
        ec = base_cap if is_wb else _effective_cap(base_cap, boost)
        return dom, q > 0.0, q, base_cap, ec, is_wb
    if name.startswith("d3_cc_"):
        ec = _effective_cap(base_cap, (0.15, 2.0))
        q = {"S1": 1.0, "S2": 1.2, "S3a": 0.6, "S3b": 0.5}.get(stage, 1.0)
        return "web", q > 0.0, q, base_cap, ec, False
    if name.startswith("pool_v"):
        q = {"S1": 0.85, "S2": 0.4, "S3a": 0.0, "S3b": 0.0}.get(stage, 0.0)
        return "web", q > 0.0, q, base_cap, base_cap, False
    if name.startswith("ufw_"):
        q = {"S1": 1.2, "S2": 1.5, "S3a": 1.2, "S3b": 1.0}.get(stage, 1.0)
        return "web", q > 0.0, q, base_cap, base_cap, False
    if name.startswith("midtrain_") or name.startswith("rsn_"):
        if "reasoning_short" in name:
            q = {"S1": 1.0, "S2": 1.0, "S3a": 1.0, "S3b": 0.0}.get(stage, 0.0)
            return "reasoning", q > 0.0, q, base_cap, base_cap, False
        if "reasoning_long" in name:
            q = {"S1": 0.0, "S2": 0.0, "S3a": 0.0, "S3b": 1.0}.get(stage, 0.0)
            return "reasoning", q > 0.0, q, base_cap, base_cap, False
        q = {"S1": 0.0, "S2": 1.0, "S3a": 1.5, "S3b": 1.0}.get(stage, 0.0)
        return "instruction", q > 0.0, q, base_cap, base_cap, False

    lane = str(index_meta.get("lane", "") or "").lower()
    dom_meta = str(index_meta.get("domain", "") or "").lower()
    if lane in ("web", "pdf"):
        return "web", True, 1.0, base_cap, base_cap, False
    if lane in ("code", "code_synthetic"):
        return "code", True, 0.5 if "synth" in lane else 1.0, base_cap, base_cap, False
    if lane in ("math", "formal"):
        return "math", True, 1.0, base_cap, base_cap, False
    if lane in ("math_synthetic", "formal_synthetic"):
        ok = stage in ("S3a", "S3b")
        return "math", ok, 1.0 if ok else 0.0, base_cap, base_cap, False
    if lane in ("science", "science_pdf", "science_synthetic", "govpdf"):
        return "science", True, 1.0, base_cap, base_cap, False
    if lane in ("books", "fiction_tos", "news_ocr", "esoteric", "minds", "modern", "nc", "synthetic_translation"):
        return "books", True, 1.0, base_cap, base_cap, is_wb
    if lane in ("wiki", "qa", "synthetic"):
        return "knowledge", True, 1.0, base_cap, base_cap, False
    if lane == "legal":
        return "legal", True, 1.0, base_cap, base_cap, False
    if lane == "dialogue":
        return "dialogue", True, 1.0, base_cap, base_cap, False
    if lane == "midtrain":
        ok = stage != "S1"
        return "midtrain", ok, 1.0 if ok else 0.0, base_cap, base_cap, False
    if lane == "instruction":
        ok = stage != "S1"
        return "instruction", ok, 1.0 if ok else 0.0, base_cap, base_cap, False
    if dom_meta == "code":
        return "code", True, 1.0, base_cap, base_cap, False
    return "web", True, 1.0, base_cap, base_cap, False


# ---------------------------------------------------------------------------
# Bijective Feistel PRP & seam-safe epoch ordering
# ---------------------------------------------------------------------------

def _blake2_u64(key: bytes, *parts: bytes) -> int:
    h = hashlib.blake2b(digest_size=8, key=key[:64])
    for part in parts:
        h.update(len(part).to_bytes(4, "little"))
        h.update(part)
    return int.from_bytes(h.digest(), "little")


def _derive_key(*parts: str) -> bytes:
    h = hashlib.blake2b(digest_size=32)
    for part in parts:
        b = part.encode("utf-8")
        h.update(len(b).to_bytes(4, "little"))
        h.update(b)
    return h.digest()


def feistel_perm(index: int, n: int, key: bytes) -> int:
    """Exact O(1)-memory cycle-walking 4-round Feistel PRP over ``[0, n)``."""
    if n <= 0:
        raise ValueError(f"permutation size must be positive, got {n}")
    if not (0 <= index < n):
        raise ValueError(f"index {index} out of range [0, {n})")
    if n == 1:
        return 0
    bits = max(2, (n - 1).bit_length())
    half_l = bits // 2
    half_r = bits - half_l
    mask_l = (1 << half_l) - 1
    mask_r = (1 << half_r) - 1
    x = index
    while True:
        left = (x >> half_r) & mask_l
        right = x & mask_r
        for r in range(4):
            f_in = (r << 56) | right
            f_out = _blake2_u64(key, f_in.to_bytes(8, "little"))
            mask_target = mask_l if (r % 2 == 0) else mask_r
            left, right = right, left ^ (f_out & mask_target)
        x = ((left & mask_l) << half_r) | (right & mask_r)
        if x < n:
            return x


def feistel_inv(value: int, n: int, key: bytes) -> int:
    """Exact inverse of ``feistel_perm(index, n, key)``."""
    if n <= 0:
        raise ValueError(f"permutation size must be positive, got {n}")
    if not (0 <= value < n):
        raise ValueError(f"value {value} out of range [0, {n})")
    if n == 1:
        return 0
    bits = max(2, (n - 1).bit_length())
    half_l = bits // 2
    half_r = bits - half_l
    mask_l = (1 << half_l) - 1
    mask_r = (1 << half_r) - 1
    x = value
    while True:
        left = (x >> half_r) & mask_l
        right = x & mask_r
        for r in range(3, -1, -1):
            # Forward step was: (L', R') = (R, L ^ F(r, R))
            # So R = L', L = R' ^ F(r, L').
            prev_r = left
            f_in = (r << 56) | prev_r
            f_out = _blake2_u64(key, f_in.to_bytes(8, "little"))
            mask_target = mask_l if (r % 2 == 0) else mask_r
            prev_l = right ^ (f_out & mask_target)
            left, right = prev_l, prev_r
        x = ((left & mask_l) << half_r) | (right & mask_r)
        if x < n:
            return x


def seam_safe_epoch_block(
    run_genesis: str,
    member: str,
    n_blocks: int,
    epoch: int,
    rank: int,
    *,
    seam_frac: float = 0.10,
) -> int:
    """O(1)-memory bijective block permutation enforcing the 10% cross-epoch seam rule.

    For ``epoch == 0`` (or ``n_blocks < 10``), returns ``feistel_perm(rank, n_blocks, k_0)``.
    For ``epoch > 0``, pairs each rank ``r`` in the first ``seam = floor(seam_frac * n_blocks)``
    positions with a deterministic interior partner ``p(r) = seam + r`` (which sits in
    ``[seam, 2*seam)`` and NEVER in the last 10% since ``2*seam <= n_blocks - seam`` for
    ``seam_frac <= 0.10``). If the block at ``r`` appeared in the last ``seam`` ranks of
    ``epoch - 1`` (and its interior partner did not), the two are swapped — maintaining an
    exact bijection over ``[0, n_blocks)`` with guaranteed zero 10%-seam violations when
    non-conflicting interior partners exist.
    """
    if n_blocks <= 0:
        raise ValueError(f"{member}: n_blocks must be positive, got {n_blocks}")
    if not (0 <= rank < n_blocks):
        raise ValueError(f"{member}: rank {rank} out of range [0, {n_blocks})")
    key_cur = _derive_key(run_genesis, "blk_perm", member, str(epoch))
    if epoch == 0 or n_blocks < 10:
        return feistel_perm(rank, n_blocks, key_cur)
    seam = max(1, int(math.floor(n_blocks * seam_frac)))
    if 3 * seam > n_blocks:
        return feistel_perm(rank, n_blocks, key_cur)
    key_prev = _derive_key(run_genesis, "blk_perm", member, str(epoch - 1))
    tail_lo = n_blocks - seam

    def _in_prev_tail(blk_id: int) -> bool:
        return feistel_inv(blk_id, n_blocks, key_prev) >= tail_lo

    # Deterministic involution on disjoint pairs (r, seam + r) for r in [0, seam).
    # For any pair where r's candidate was in prev_tail, swap (r, partner) — and if partner
    # also happened to be in prev_tail, try offset 2*seam + r (up to 4 disjoint bands).
    max_bands = min(4, (n_blocks - 2 * seam) // seam)
    if rank < seam:
        cand = feistel_perm(rank, n_blocks, key_cur)
        if not _in_prev_tail(cand):
            return cand
        for band in range(1, max_bands + 1):
            partner = band * seam + rank
            p_cand = feistel_perm(partner, n_blocks, key_cur)
            if not _in_prev_tail(p_cand):
                return p_cand
        return cand

    # Check if this rank is the winning interior partner for some r in [0, seam).
    band = rank // seam
    if 1 <= band <= max_bands:
        r = rank - band * seam
        r_cand = feistel_perm(r, n_blocks, key_cur)
        if _in_prev_tail(r_cand):
            # Find which band was chosen for r
            for b in range(1, max_bands + 1):
                p_cand = feistel_perm(b * seam + r, n_blocks, key_cur)
                if not _in_prev_tail(p_cand):
                    if b == band:
                        return r_cand
                    break
    return feistel_perm(rank, n_blocks, key_cur)


def in_block_doc_rotation(run_genesis: str, member: str, epoch: int, block_idx: int, n_docs: int) -> int:
    """Deterministic per-(epoch, block) document rotation matching ``assembler.py``."""
    if n_docs <= 1:
        return 0
    key = _derive_key(run_genesis, "doc_rot", member, str(epoch), str(block_idx))
    return int.from_bytes(key[:8], "little") % n_docs


# ---------------------------------------------------------------------------
# Merkle commitment helpers for canon_blocks:1 members
# ---------------------------------------------------------------------------

def compute_member_file_merkle(index_meta: Mapping[str, Any]) -> tuple[bytes, list[bytes]]:
    """Compute ``files_merkle_root`` over all file entries in a member's ``index.json``."""
    files = index_meta.get("files") or []
    if not files:
        raise ValueError(f"member {index_meta.get('member')!r} has no files in index.json")
    leaves: list[bytes] = []
    for f_idx, f in enumerate(files):
        s_sha = bytes.fromhex(str(f["sidecar_sha256"]))
        b_sha = bytes.fromhex(str(f["blocks_sha256"]))
        leaves.append(file_entry_leaf_hash(f_idx, s_sha, b_sha, int(f["n_blocks"]), int(f["tokens"])))
    return MerkleTree(leaves).root, leaves


def compute_sidecar_block_merkle(
    sidecar_path: Path,
    *,
    expected_sidecar_sha256: str | None = None,
) -> tuple[bytes, MerkleTree]:
    """Build the exact per-file binary Merkle tree over every block leaf in a ``.side.npz``."""
    if expected_sidecar_sha256:
        h = hashlib.sha256()
        with sidecar_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        actual = h.hexdigest()
        if actual != expected_sidecar_sha256:
            raise ValueError(f"sidecar sha256 mismatch for {sidecar_path}: {actual[:16]} != {expected_sidecar_sha256[:16]}")
    with np.load(sidecar_path, allow_pickle=False) as z:
        blk_ntok = np.ascontiguousarray(z["blk_ntok"], dtype=np.uint32)
        blk_sha = np.ascontiguousarray(z["blk_sha256"], dtype=np.uint8)
        blk_class = (
            np.ascontiguousarray(z["blk_class"], dtype=np.uint32)
            if "blk_class" in z
            else np.zeros(blk_ntok.size, dtype=np.uint32)
        )
        blk_entry = np.ascontiguousarray(z["blk_entry"], dtype=np.uint64)
        n_entries = int(blk_entry[-1]) if blk_entry.size else 0
        wire = np.zeros(n_entries, dtype=ENTRY_WIRE_V2_DTYPE)
        if n_entries:
            wire["gid"] = z["e_gid"]
            wire["family"] = z["e_family"] if "e_family" in z else z["e_gid"]
            wire["off"] = z["e_off"]
            wire["len"] = z["e_len"]
            wire["chunk"] = z["e_chunk"]
            wire["nchunks"] = z["e_nchunks"]
            wire["mult"] = z["e_mult"] if "e_mult" in z else 1
            wire["label"] = z["e_label"] if "e_label" in z else 0
            wire["eos"] = z["e_eos"]
            wire["flags"] = z["e_flags"] if "e_flags" in z else 0
    if hasattr(os, "posix_fadvise"):
        try:
            _fd = os.open(sidecar_path, os.O_RDONLY)
            try:
                os.posix_fadvise(_fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(_fd)
        except OSError:
            pass
    n_blk = int(blk_ntok.size)
    wire_mv = memoryview(wire.view(np.uint8))
    esize = ENTRY_WIRE_V2_DTYPE.itemsize
    leaves: list[bytes] = []
    for b in range(n_blk):
        e0 = int(blk_entry[b])
        e1 = int(blk_entry[b + 1])
        leaves.append(
            block_leaf_hash(
                int(blk_ntok[b]),
                bytes(blk_sha[b].tobytes()),
                int(blk_class[b]),
                wire_mv[e0 * esize : e1 * esize],
            )
        )
    tree = MerkleTree(leaves)
    return tree.root, tree


def _compute_member_blocks_merkle_root(
    gen_dir: Path,
    index_meta: Mapping[str, Any],
    *,
    merkle_cache_dir: Path | None = None,
    workers: int = 8,
    write_cidx: bool = False,
) -> str:
    files = index_meta.get("files") or []
    member = str(index_meta["member"])
    if merkle_cache_dir is not None:
        merkle_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = merkle_cache_dir / f"{member}.file_roots.json"
        cached: dict[str, str] = {}
        if cache_path.is_file():
            try:
                raw_c = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw_c, dict):
                    cached = {str(k): str(v) for k, v in raw_c.items()}
            except Exception:
                cached = {}
        # Fast path: every file's sidecar_sha256 already cached in <member>.file_roots.json
        if not write_cidx and files and all(
            len(cached.get(str(f["sidecar_sha256"]), "")) == 64 for f in files
        ):
            roots = [bytes.fromhex(cached[str(f["sidecar_sha256"])]) for f in files]
            return MerkleTree(roots).root.hex()

        if write_cidx:
            from mesh.data.canon_index import preseal_member_cidx

            root, file_roots = preseal_member_cidx(
                gen_dir, index_meta, merkle_cache_dir, workers=workers
            )
            cache = {str(f["sidecar_sha256"]): r.hex() for f, r in zip(files, file_roots)}
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache, sort_keys=True), encoding="utf-8")
            tmp.replace(cache_path)
            return root.hex()

        # Compute missing file roots in RAM in parallel (zero multi-GB .cidx disk bloat during sealing)
        from concurrent.futures import ThreadPoolExecutor

        def _one(f: Mapping[str, Any]) -> tuple[str, bytes]:
            s_sha = str(f["sidecar_sha256"])
            hx = cached.get(s_sha, "")
            if len(hx) == 64:
                return s_sha, bytes.fromhex(hx)
            r, _ = compute_sidecar_block_merkle(gen_dir / str(f["sidecar"]), expected_sidecar_sha256=s_sha)
            return s_sha, r

        if workers > 1 and len(files) > 1:
            with ThreadPoolExecutor(max_workers=min(int(workers), len(files))) as pool:
                pairs = list(pool.map(_one, files))
        else:
            pairs = [_one(f) for f in files]
        file_roots = [r for _, r in pairs]
        cache = {s_sha: r.hex() for s_sha, r in pairs}
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, sort_keys=True), encoding="utf-8")
        tmp.replace(cache_path)
        return MerkleTree(file_roots).root.hex()

    file_roots_no_cache: list[bytes] = []
    for f in files:
        s_sha = str(f["sidecar_sha256"])
        root, _ = compute_sidecar_block_merkle(gen_dir / str(f["sidecar"]), expected_sidecar_sha256=s_sha)
        file_roots_no_cache.append(root)
    return MerkleTree(file_roots_no_cache).root.hex()


# ---------------------------------------------------------------------------
# Manifest verification & member discovery
# ---------------------------------------------------------------------------

def manifest_digest(manifest: Mapping[str, Any]) -> str:
    return manifest_body_digest(manifest).hex()


def verify_manifest(manifest: Mapping[str, Any]) -> None:
    if not isinstance(manifest, Mapping):
        raise ValueError("manifest must be a mapping")
    if manifest.get("format") not in ("dataserve_manifest:1", MANIFEST_FORMAT):
        raise ValueError(f"unsupported manifest format {manifest.get('format')!r}")
    if manifest.get("tokenizer") != PRODUCTION_TOKENIZER:
        raise ValueError(f"manifest tokenizer {manifest.get('tokenizer')!r} != {PRODUCTION_TOKENIZER!r}")
    if manifest.get("canon_tokenizer") != CANON_TOKENIZER:
        raise ValueError(f"manifest canon_tokenizer {manifest.get('canon_tokenizer')!r} != {CANON_TOKENIZER!r}")
    if int(manifest.get("vocab", 0)) != PRODUCTION_VOCAB:
        raise ValueError(f"manifest vocab {manifest.get('vocab')!r} != {PRODUCTION_VOCAB}")
    if int(manifest.get("eos", -1)) != PRODUCTION_EOS:
        raise ValueError(f"manifest eos {manifest.get('eos')!r} != {PRODUCTION_EOS}")
    if manifest.get("format") == MANIFEST_FORMAT:
        if manifest.get("tokenizer_sha256") != TOKENIZER_SHA256_HEX:
            raise ValueError("manifest tokenizer_sha256 mismatch")
    expected = str(manifest.get("manifest_sha256", ""))
    actual = manifest_digest(manifest)
    if expected != actual:
        raise ValueError(f"manifest_sha256 mismatch: expected {expected[:16]}..., got {actual[:16]}...")
    members = manifest.get("members")
    if not isinstance(members, list) or not members:
        raise ValueError("manifest contains no active members")
    seen: set[str] = set()
    total_w = 0
    total_quota = 0
    for row in members:
        name = str(row["member"])
        if name in seen:
            raise ValueError(f"duplicate member {name!r} in manifest")
        seen.add(name)
        if int(row["train_blocks"]) <= 0:
            raise ValueError(f"member {name!r} has non-positive train_blocks")
        if int(row["train_blocks"]) + int(row.get("val_blocks", 0)) > int(row["n_blocks"]):
            raise ValueError(f"member {name!r} train_blocks + val_blocks exceeds n_blocks")
        w = int(row["weight_int"])
        if w <= 0:
            raise ValueError(f"member {name!r} has non-positive weight_int")
        total_w += w
        if manifest.get("format") == MANIFEST_FORMAT:
            if len(str(row.get("files_merkle_root", ""))) != 64:
                raise ValueError(f"member {name!r} missing 32-byte files_merkle_root")
            quota = int(row.get("stage_quota_tokens", 0))
            if quota <= 0:
                raise ValueError(f"member {name!r} has non-positive stage_quota_tokens")
            total_quota += quota
            cap = float(row["cap"])
            prior_tok = max(0, int(row.get("prior_consumed_tokens", 0)))
            implied = (quota + prior_tok) / max(1, int(row["tokens"]))
            if not is_cap_exempt(name) and implied > cap + 1e-6:
                raise ValueError(
                    f"member {name!r} violates cap: cumulative_traversals={implied:.4f} > cap={cap:.4f}"
                )
    if total_w != WEIGHT_SCALE:
        raise ValueError(f"manifest weight_int sum {total_w} != {WEIGHT_SCALE}")
    if manifest.get("format") == MANIFEST_FORMAT:
        if int(manifest.get("stage_tokens", 0)) != total_quota:
            raise ValueError(f"manifest stage_tokens {manifest.get('stage_tokens')} != sum(member quotas) {total_quota}")
        expected_mr = compute_manifest_merkle_root(members).hex()
        if str(manifest.get("manifest_merkle_root", "")) != expected_mr:
            raise ValueError("manifest_merkle_root mismatch")


def _discover_index_files(canon_root: Path) -> dict[str, tuple[str, Path, bytes, dict[str, Any]]]:
    """Read-only discovery of ``canon_blocks:1`` members under ``canon_root``.

    Prefers published ``<canon_root>/blocks/<member>`` symlinks when present (per
    ``canon/DESIGN.md``), falling back to ``<canon_root>/<gen>/index.json`` directories.
    Enforces both tokenizer name and EOS on every member index.
    """
    found: dict[str, tuple[str, Path, bytes, dict[str, Any]]] = {}
    root = Path(canon_root)
    if not root.is_dir():
        raise FileNotFoundError(f"canon_root does not exist: {root}")

    # Prefer published blocks/<member> symlinks if present
    blocks_dir = root / "blocks"
    candidates: list[tuple[str, Path]] = []
    if blocks_dir.is_dir():
        for child in sorted(blocks_dir.iterdir()):
            if child.name.startswith("."):
                continue
            resolved = child.resolve()
            if resolved.is_dir() and (resolved / "index.json").is_file():
                rel = str(resolved.relative_to(root.resolve())) if resolved.is_relative_to(root.resolve()) else child.name
                candidates.append((rel, resolved / "index.json"))
    if not candidates:
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            idx_path = child / "index.json"
            if idx_path.is_file():
                candidates.append((child.name, idx_path))

    for gen_rel, idx_path in candidates:
        raw = idx_path.read_bytes()
        meta = json.loads(raw)
        if meta.get("format") != "canon_blocks:1":
            continue
        if int(meta.get("eos", -1)) != PRODUCTION_EOS:
            raise ValueError(f"{idx_path}: eos {meta.get('eos')} != {PRODUCTION_EOS}")
        if str(meta.get("tokenizer", "")) != CANON_TOKENIZER:
            raise ValueError(f"{idx_path}: tokenizer {meta.get('tokenizer')!r} != {CANON_TOKENIZER!r}")
        member = str(meta["member"])
        if member not in found or gen_rel > found[member][0]:
            found[member] = (gen_rel, idx_path, raw, meta)
    return found


# ---------------------------------------------------------------------------
# Cap-enforcing UniMax water-filling schedule (P0-3)
# ---------------------------------------------------------------------------

def _weights_from_quotas(quotas: Mapping[str, int]) -> dict[str, int]:
    """Convert positive token quotas to exact integer weights summing to ``WEIGHT_SCALE``."""
    positive = {m: int(q) for m, q in quotas.items() if int(q) > 0}
    total = sum(positive.values())
    if total <= 0:
        raise ValueError("cannot compute weights from empty/zero quotas")
    scaled = {m: (q / total) * WEIGHT_SCALE for m, q in positive.items()}
    ints = {m: max(1, int(math.floor(v))) for m, v in scaled.items()}
    diff = WEIGHT_SCALE - sum(ints.values())
    if diff > 0:
        order = sorted(scaled, key=lambda m: (scaled[m] - math.floor(scaled[m]), m), reverse=True)
        for m in order[:diff]:
            ints[m] += 1
    elif diff < 0:
        order = sorted((m for m in ints if ints[m] > 1), key=lambda m: (scaled[m] - math.floor(scaled[m]), m))
        for m in order[: -diff]:
            ints[m] -= 1
    assert sum(ints.values()) == WEIGHT_SCALE, f"weight sum mismatch: {sum(ints.values())}"
    return ints


def replan_remaining_weights(
    stage_quotas: Mapping[str, int],
    consumed_tokens: Mapping[str, int] | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Compute remaining quotas and SWRR weights across all members (P1-4).

    When a late member (e.g. ``stackv3_hyg``) is admitted mid-stage after existing members
    have already consumed tokens, SWRR weights MUST be proportional to REMAINING quota
    ``max(0, stage_quota - consumed)`` rather than whole-stage quota. Otherwise existing
    members finish early and the late member forms a massive single-member tail.

    Returns ``(remaining_quotas, weight_ints)``.
    """
    consumed = consumed_tokens or {}
    remaining = {
        m: max(0, int(q) - max(0, int(consumed.get(m, 0))))
        for m, q in stage_quotas.items()
    }
    pos_rem = {m: r for m, r in remaining.items() if r > 0}
    if not pos_rem:
        # All members exhausted; fall back to stage quotas for metadata completeness
        return remaining, _weights_from_quotas(stage_quotas)
    # Every active member keeps weight proportional to remaining quota (exhausted members get 1/1e9
    # only if needed by schema, or omitted from active SWRR; here we assign exact remaining weights
    # and enforce >=1 only if all members must remain in manifest while marking remaining_quota_tokens=0).
    all_names = sorted(stage_quotas)
    rem_weights = _weights_from_quotas(pos_rem)
    # Give already-exhausted members weight_int=1 stolen from largest active member so manifest
    # schema (weight_int > 0) stays valid while scheduler immediately marks allocated >= quota as exhausted!
    exhausted = [m for m in all_names if remaining[m] == 0]
    if exhausted:
        largest = max(rem_weights, key=lambda m: (rem_weights[m], m))
        for em in exhausted:
            if rem_weights[largest] > 1:
                rem_weights[largest] -= 1
                rem_weights[em] = 1
            else:
                # Re-pick largest
                largest = max(rem_weights, key=lambda m: (rem_weights[m], m))
                rem_weights[largest] -= 1
                rem_weights[em] = 1
    assert sum(rem_weights.values()) == WEIGHT_SCALE
    return remaining, rem_weights


def _member_cap_headroom(
    m: Mapping[str, Any],
    *,
    stage: str,
    prior_consumed_tokens: Mapping[str, int] | None = None,
    prior_s3_tokens: Mapping[str, int] | None = None,
) -> int:
    """Remaining token cap headroom for ``m`` after carrying over prior-stage traversals (P1-3).

    Enforces:
      1. Cumulative run exposure <= ``eff_cap * unique_tokens`` (unless cap_exempt).
      2. PLAN §5 rule 2 (``assembler.py:1200-1206``): ``S3a + S3b <= min(cap, 3.0) * unique_tokens``
         for all non-exempt members.
    """
    name = str(m["member"])
    uniq = float(m["tokens"])
    prior = max(0, int((prior_consumed_tokens or {}).get(name, 0)))
    total_cap_tok = int(math.floor(uniq * float(m["eff_cap"])))
    headroom = max(0, total_cap_tok - prior)
    if str(stage).upper().startswith("S3") and not is_cap_exempt(name):
        s3_lim = min(float(m["cap"]), 3.0)
        s3_prior = max(0, int((prior_s3_tokens or {}).get(name, 0)))
        s3_cap_tok = int(math.floor(uniq * s3_lim))
        headroom = min(headroom, max(0, s3_cap_tok - s3_prior))
    return headroom


def _waterfill_domain(
    members: list[dict[str, Any]],
    target_tokens: float,
    *,
    stage: str = "S1",
    absent_virtual_score: float = 0.0,
    prior_consumed_tokens: Mapping[str, int] | None = None,
    prior_s3_tokens: Mapping[str, int] | None = None,
) -> tuple[dict[str, int], int]:
    """Quality-weighted water-filling strictly under carried-over per-member caps."""
    if not members or target_tokens <= 0.0:
        return {}, int(round(max(0.0, target_tokens)))

    present_scores = {m["member"]: max(1.0, float(m["tokens"])) * float(m["quality"]) for m in members}
    total_present_score = sum(present_scores.values())
    if total_present_score <= 0.0:
        return {}, int(round(target_tokens))

    effective_target = target_tokens * (total_present_score / (total_present_score + max(0.0, absent_virtual_score)))
    absent_shortfall = target_tokens - effective_target

    caps_tok = {
        m["member"]: _member_cap_headroom(
            m,
            stage=stage,
            prior_consumed_tokens=prior_consumed_tokens,
            prior_s3_tokens=prior_s3_tokens,
        )
        for m in members
    }
    alloc: dict[str, float] = {m["member"]: 0.0 for m in members}
    remaining = effective_target
    active = [m["member"] for m in members if caps_tok[m["member"]] > 0]

    while remaining > 1.0 and active:
        score_sum = sum(present_scores[name] for name in active)
        if score_sum <= 0.0:
            break
        capped_any = False
        next_active: list[str] = []
        distributed = 0.0
        for name in active:
            room = caps_tok[name] - alloc[name]
            if room <= 0.0:
                continue
            share = remaining * (present_scores[name] / score_sum)
            if share >= room:
                alloc[name] += room
                distributed += room
                capped_any = True
            else:
                next_active.append(name)
        if not capped_any:
            for name in next_active:
                share = remaining * (present_scores[name] / score_sum)
                alloc[name] += share
                distributed += share
            remaining = max(0.0, remaining - distributed)
            break
        remaining = max(0.0, remaining - distributed)
        active = next_active

    quotas = {
        name: min(caps_tok[name], max(1, int(round(val)))) if val > 0.0 and caps_tok[name] > 0 else 0
        for name, val in alloc.items()
    }
    cap_shortfall = max(0.0, effective_target - sum(quotas.values()))
    return quotas, int(round(absent_shortfall + cap_shortfall))


def _compute_stage_schedule(
    eligible: list[dict[str, Any]],
    *,
    stage: str,
    target_stage_tokens: int,
    budget_point: str = "5T",
    stage_run_fraction: float | None = None,
    allow_planned_late_reservation: bool = True,
    prior_consumed_tokens: Mapping[str, int] | None = None,
    prior_s3_tokens: Mapping[str, int] | None = None,
    consumed_tokens: Mapping[str, int] | None = None,
    assembler_stage_shares: Mapping[str, float] | None = None,
    explicit_member_weights: Mapping[str, int] | None = None,
    explicit_weight_scale: int = WEIGHT_SCALE,
) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, float], dict[str, Any]]:
    """Compute cap-respecting per-member quotas, remaining quotas, and exact integer weights.

    Reproduces ``ops/data/corpus10t/canon/assembler.py`` stage planning:
      * Pure work-budget members (``eso_*``, ``minds_*``) take their exact ``DEFAULT_REPETITION``
        run exposure at ``budget_point``, carved run-uniformly out of total stage tokens BEFORE
        stage domain shares (``assembler.py:1167-1177``).
      * When ``assembler_stage_shares`` is supplied (exact ``plan.json`` parity mode), non-wb
        members take ``round(share * (target_stage_tokens - carve))`` clamped to cap headroom.
      * Prior-stage consumed tokens are carried over and deducted from per-member cap headroom,
        plus ``S3a + S3b <= min(cap, 3.0)`` (``assembler.py:1200-1206``).
      * When ``consumed_tokens`` is supplied (mid-stage P1-4 revision re-planning), SWRR
        ``weight_int`` is derived from REMAINING quota ``max(0, quota - consumed)``.
    """
    domain_targets = STAGE_DOMAIN_TARGETS.get(stage)
    if domain_targets is None:
        raise ValueError(f"unsupported stage {stage!r}; expected one of {sorted(STAGE_DOMAIN_TARGETS)}")

    by_name = {r["member"]: r for r in eligible}
    present_names = set(by_name)
    if not eligible:
        raise ValueError(f"no {stage}-eligible members present")

    # Stage fraction of full run for uniform work-budget carving (assembler.py:1167-1174).
    if stage_run_fraction is None:
        st_map = DEFAULT_STAGE_TOKENS.get(budget_point, DEFAULT_STAGE_TOKENS["5T"])
        run_tot = float(sum(st_map.values()))
        stage_run_fraction = float(st_map.get(stage, target_stage_tokens)) / max(1.0, run_tot)

    quotas: dict[str, int] = {}
    domain_shortfalls: dict[str, int] = {}
    absent_planned: list[dict[str, Any]] = []

    if explicit_member_weights is not None:
        # Owner-signed per-member weights mode: allocate stage_tokens directly by signed weights,
        # strictly clamped to each member's cap headroom (no epoch cap violation).
        scale = max(1, int(explicit_weight_scale))
        carve_tokens = 0
        for m in eligible:
            name = m["member"]
            wi = int(explicit_member_weights.get(name, 0))
            if wi <= 0:
                continue
            want = max(1, int(round(float(target_stage_tokens) * (float(wi) / float(scale)))))
            headroom = _member_cap_headroom(
                m,
                stage=stage,
                prior_consumed_tokens=prior_consumed_tokens,
                prior_s3_tokens=prior_s3_tokens,
            )
            q_tok = min(headroom, want)
            if q_tok > 0:
                quotas[name] = q_tok
    else:
        # Step 1: Carve pure work-budget members (eso_*, minds_*) run-uniformly BEFORE shares.
        wb_members = [
            r for r in eligible
            if r["is_work_budget"] and (assembler_stage_shares is None or r["member"] not in assembler_stage_shares)
        ]
        non_wb_all = [r for r in eligible if r not in wb_members]
        carve_tokens = 0
        for m in wb_members:
            run_ep = float(m.get("wb_run_epochs") or lookup_work_budget_run_epochs(m["member"], budget_point=budget_point) or 1.0)
            # Total run budget for this work-budget member (capped for non-exempt minds_*, exempt for eso_*)
            run_budget_tok = int(round(float(m["tokens"]) * run_ep))
            stage_wb_tok = int(math.floor(run_budget_tok * float(stage_run_fraction)))
            headroom = _member_cap_headroom(
                m,
                stage=stage,
                prior_consumed_tokens=prior_consumed_tokens,
                prior_s3_tokens=prior_s3_tokens,
            )
            q_tok = min(headroom, max(1, stage_wb_tok)) if headroom > 0 and stage_wb_tok > 0 else 0
            if q_tok > 0:
                quotas[m["member"]] = q_tok
                carve_tokens += q_tok

        share_pool_tokens = max(0.0, float(target_stage_tokens) - float(carve_tokens))

        if assembler_stage_shares is not None:
            # Exact assembler.py plan.json parity mode: quota = round(share * (stage_tokens - carve))
            for m in non_wb_all:
                name = m["member"]
                sh = float(assembler_stage_shares.get(name, 0.0))
                if sh <= 0.0:
                    continue
                want = int(round(sh * share_pool_tokens))
                headroom = _member_cap_headroom(
                    m,
                    stage=stage,
                    prior_consumed_tokens=prior_consumed_tokens,
                    prior_s3_tokens=prior_s3_tokens,
                )
                q_tok = min(headroom, want)
                if q_tok > 0:
                    quotas[name] = q_tok
        else:
            by_domain: dict[str, list[dict[str, Any]]] = {}
            for row in non_wb_all:
                by_domain.setdefault(row["plan_domain"], []).append(row)

            absent_score_by_dom: dict[str, float] = {}
            if allow_planned_late_reservation and len(present_names) >= 16:
                for late_name, (dom, nom_toks, q_s1) in PLANNED_LATE_MEMBERS.items():
                    if late_name in present_names or domain_targets.get(dom, 0.0) <= 0.0:
                        continue
                    q = q_s1 if stage == "S1" else 0.0
                    if q <= 0.0:
                        continue
                    absent_score_by_dom[dom] = absent_score_by_dom.get(dom, 0.0) + float(nom_toks) * q
                    absent_planned.append({
                        "member": late_name,
                        "plan_domain": dom,
                        "nominal_unique_tokens": nom_toks,
                        "reason": "not_yet_on_corpus_root",
                    })

            present_dom_sum = sum(domain_targets.get(d, 0.0) for d in by_domain)
            if present_dom_sum <= 0.0 and not quotas:
                raise ValueError(f"no present domains have positive target weight in {stage}")

            small_slice = len(present_names) < 16
            for dom, target_frac in domain_targets.items():
                if target_frac <= 0.0:
                    continue
                eff_frac = (target_frac / present_dom_sum) if (small_slice and present_dom_sum > 0.0) else target_frac
                dom_target_tok = share_pool_tokens * eff_frac
                members = by_domain.get(dom)
                if not members:
                    if not small_slice:
                        domain_shortfalls[dom] = int(round(dom_target_tok))
                    continue
                dom_q, dom_sf = _waterfill_domain(
                    members,
                    dom_target_tok,
                    stage=stage,
                    absent_virtual_score=absent_score_by_dom.get(dom, 0.0),
                    prior_consumed_tokens=prior_consumed_tokens,
                    prior_s3_tokens=prior_s3_tokens,
                )
                quotas.update(dom_q)
                if dom_sf > 0:
                    domain_shortfalls[dom] = dom_sf

    # If mid-stage consumed_tokens is provided, ensure no existing member's stage quota drops below
    # what was already consumed (conservation across revision boundary), bounded by cap headroom.
    if consumed_tokens:
        for m, c_tok in consumed_tokens.items():
            c_int = max(0, int(c_tok))
            if m in by_name and c_int > quotas.get(m, 0):
                headroom = _member_cap_headroom(
                    by_name[m],
                    stage=stage,
                    prior_consumed_tokens=prior_consumed_tokens,
                    prior_s3_tokens=prior_s3_tokens,
                )
                quotas[m] = min(headroom, max(quotas.get(m, 0), c_int))

    quotas = {m: q for m, q in quotas.items() if q > 0}
    stage_tokens = sum(quotas.values())
    if stage_tokens <= 0:
        raise ValueError("cap-enforcing schedule produced 0 stage tokens")

    # P1-4: Compute SWRR weights from REMAINING quotas when consumed_tokens is provided.
    remaining_quotas, ints = replan_remaining_weights(quotas, consumed_tokens)

    realized_domains: dict[str, float] = {}
    for row in eligible:
        m = row["member"]
        if m in ints:
            realized_domains[row["plan_domain"]] = realized_domains.get(row["plan_domain"], 0.0) + ints[m] / WEIGHT_SCALE

    summary = {
        "stage_tokens": stage_tokens,
        "remaining_stage_tokens": sum(remaining_quotas.values()),
        "work_budget_carve_tokens": carve_tokens,
        "target_stage_tokens": int(target_stage_tokens),
        "shortfall_tokens": max(0, int(target_stage_tokens) - stage_tokens),
        "domain_shortfalls": domain_shortfalls,
        "absent_planned_members": absent_planned,
    }
    return quotas, remaining_quotas, ints, realized_domains, summary


def build_stage_manifest(
    canon_root: str | Path,
    *,
    stage: str = "S1",
    target_stage_tokens: int = 3_000_000_000_000,
    budget_point: str = "5T",
    relaxed_caps: bool = False,
    revision: int = 0,
    activate_at_clock: int = 0,
    include_droppable: bool = True,
    member_filter: Sequence[str] | None = None,
    val_contracts: Mapping[str, Any] | None = None,
    previous_manifest: Mapping[str, Any] | None = None,
    seal_block_merkle: bool = False,
    merkle_cache_dir: str | Path | None = None,
    allow_planned_late_reservation: bool = True,
    prior_consumed_tokens: Mapping[str, int] | None = None,
    prior_s3_tokens: Mapping[str, int] | None = None,
    consumed_tokens: Mapping[str, int] | None = None,
    stage_run_fraction: float | None = None,
    assembler_stage_shares: Mapping[str, float] | None = None,
    signed_mix_weights_env: bytes | None = None,
    control_pubkey: bytes | None = None,
    expected_binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a cap-enforcing, Merkle-committed ``dataserve_manifest:2`` from read-only ``canon_blocks:1``."""
    explicit_weights: dict[str, int] | None = None
    explicit_weight_scale = WEIGHT_SCALE
    mix_weights_cid_hex = ""
    mix_weights_sha_hex = ""
    if signed_mix_weights_env is not None:
        if control_pubkey is None:
            raise ValueError("control_pubkey is required to verify signed_mix_weights_env")
        from mesh.data.canon_trust import verify_mix_weights
        verified_w = verify_mix_weights(
            bytes(signed_mix_weights_env),
            control_pubkey=bytes(control_pubkey),
            expected_binding=expected_binding,
            expected_stage=stage,
        )
        explicit_weights = dict(verified_w["weights"])
        explicit_weight_scale = int(verified_w["weight_scale"])
        target_stage_tokens = int(verified_w["stage_tokens"])
        mix_weights_cid_hex = bytes(verified_w["cid"]).hex()
        mix_weights_sha_hex = bytes(verified_w["sha256"]).hex()

    root = Path(canon_root)
    discovered = _discover_index_files(root)
    if explicit_weights is not None:
        missing_weighted = sorted(m for m in explicit_weights if m not in discovered)
        if missing_weighted:
            raise ValueError(f"signed mix weights reference absent members: {missing_weighted}")
    allow = set(member_filter) if member_filter is not None else None
    prev_by_name = {
        row["member"]: row for row in (previous_manifest or {}).get("members", [])
    }
    cache_dir = Path(merkle_cache_dir) if merkle_cache_dir is not None else None

    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for name in sorted(discovered):
        if allow is not None and name not in allow:
            continue
        gen_rel, idx_path, raw, meta = discovered[name]
        gen_dir = idx_path.parent
        idx_sha = hashlib.sha256(raw).hexdigest()
        n_blocks = int(meta.get("n_blocks", 0))
        tokens = int(meta.get("tokens", 0))
        docs = int(meta.get("docs", 0))
        droppable = bool(meta.get("droppable", False))
        plan_domain, stage_ok, quality, base_cap, eff_cap, is_wb = classify_member(
            name, meta, stage=stage, relaxed_caps=relaxed_caps, budget_point=budget_point
        )

        if n_blocks <= 0 or tokens <= 0 or docs <= 0:
            excluded.append({"member": name, "gen_dir": gen_rel, "reason": "empty"})
            continue
        if not include_droppable and droppable:
            excluded.append({"member": name, "gen_dir": gen_rel, "reason": "droppable_excluded"})
            continue
        if explicit_weights is not None:
            if name not in explicit_weights:
                excluded.append({"member": name, "gen_dir": gen_rel, "reason": "unweighted_in_signed_mix"})
                continue
        elif assembler_stage_shares is None:
            if not stage_ok or STAGE_DOMAIN_TARGETS.get(stage, {}).get(plan_domain, 0.0) <= 0.0:
                excluded.append({"member": name, "gen_dir": gen_rel, "reason": f"ineligible_{stage}_{plan_domain}"})
                continue
        else:
            if not is_wb and float(assembler_stage_shares.get(name, 0.0)) <= 0.0:
                excluded.append({"member": name, "gen_dir": gen_rel, "reason": "zero_assembler_share"})
                continue

        files_root, _ = compute_member_file_merkle(meta)
        files_root_hex = files_root.hex()

        if name in prev_by_name:
            prev = prev_by_name[name]
            if prev["index_sha256"] != idx_sha:
                raise ValueError(
                    f"member {name!r} index_sha256 changed across revisions "
                    f"({prev['index_sha256'][:12]} != {idx_sha[:12]}); immutable members required"
                )
            if prev.get("files_merkle_root") and prev["files_merkle_root"] != files_root_hex:
                raise ValueError(f"member {name!r} files_merkle_root changed across revisions")
            blocks_root_hex = str(prev.get("blocks_merkle_root") or "")
            if seal_block_merkle and not blocks_root_hex:
                blocks_root_hex = _compute_member_blocks_merkle_root(gen_dir, meta, merkle_cache_dir=cache_dir)
        else:
            blocks_root_hex = (
                _compute_member_blocks_merkle_root(gen_dir, meta, merkle_cache_dir=cache_dir)
                if seal_block_merkle
                else ""
            )

        eligible.append({
            "member": name,
            "gen_dir": gen_rel,
            "index_sha256": idx_sha,
            "files_merkle_root": files_root_hex,
            "blocks_merkle_root": blocks_root_hex,
            "plan_domain": plan_domain,
            "canon_domain": str(meta.get("domain", "")),
            "lane": str(meta.get("lane", "")),
            "droppable": droppable,
            "tokens": tokens,
            "docs": docs,
            "n_blocks": n_blocks,
            "train_blocks": n_blocks,
            "val_blocks": 0,
            "n_files": len(meta.get("files", [])),
            "bytes": sum(int(f.get("bytes", 0)) for f in meta.get("files", [])),
            "cap": base_cap,
            "eff_cap": eff_cap,
            "quality": quality,
            "is_work_budget": is_wb,
            "wb_run_epochs": lookup_work_budget_run_epochs(name, budget_point=budget_point, index_meta=meta) if is_wb else None,
            "cap_exempt": is_cap_exempt(name),
            "has_labels": len(meta.get("labels") or {}) > 1,
            "n_labels": len(meta.get("labels") or {}),
        })

    quotas, remaining_quotas, weight_ints, realized_domains, sched_summary = _compute_stage_schedule(
        eligible,
        stage=stage,
        target_stage_tokens=target_stage_tokens,
        budget_point=budget_point,
        stage_run_fraction=stage_run_fraction,
        allow_planned_late_reservation=allow_planned_late_reservation,
        prior_consumed_tokens=prior_consumed_tokens,
        prior_s3_tokens=prior_s3_tokens,
        consumed_tokens=consumed_tokens,
        assembler_stage_shares=assembler_stage_shares,
        explicit_member_weights=explicit_weights,
        explicit_weight_scale=explicit_weight_scale,
    )

    members_out: list[dict[str, Any]] = []
    prior_map = prior_consumed_tokens or {}
    for row in eligible:
        m = row["member"]
        if m not in weight_ints:
            continue
        wi = weight_ints[m]
        q_tok = quotas[m]
        prior_tok = max(0, int(prior_map.get(m, 0)))
        implied = q_tok / max(1, int(row["tokens"]))
        cum_implied = (q_tok + prior_tok) / max(1, int(row["tokens"]))
        if not row["cap_exempt"] and cum_implied > row["cap"] + 1e-6:
            raise ValueError(
                f"internal cap violation for {m}: cumulative={cum_implied:.4f} > cap={row['cap']}"
            )
        members_out.append({
            "member": m,
            "gen_dir": row["gen_dir"],
            "index_sha256": row["index_sha256"],
            "files_merkle_root": row["files_merkle_root"],
            "blocks_merkle_root": row["blocks_merkle_root"],
            "plan_domain": row["plan_domain"],
            "lane": row["lane"],
            "droppable": row["droppable"],
            "tokens": row["tokens"],
            "docs": row["docs"],
            "n_blocks": row["n_blocks"],
            "train_blocks": row["train_blocks"],
            "val_blocks": 0,
            "n_files": row["n_files"],
            "bytes": row["bytes"],
            "cap": row["cap"],
            "eff_cap": round(row["eff_cap"], 6),
            "is_work_budget": row["is_work_budget"],
            "has_labels": row["has_labels"],
            "n_labels": row["n_labels"],
            "prior_consumed_tokens": prior_tok,
            "stage_quota_tokens": q_tok,
            "remaining_quota_tokens": int(remaining_quotas.get(m, q_tok)),
            "implied_traversals": round(implied, 6),
            "cumulative_traversals": round(cum_implied, 6),
            "weight_int": wi,
            "weight": round(wi / WEIGHT_SCALE, 10),
        })

    prev_digest = ""
    ancestors: list[str] = []
    if previous_manifest is not None:
        prev_digest = str(previous_manifest["manifest_sha256"])
        ancestors = [str(x) for x in (previous_manifest.get("ancestor_digests") or [])]
        if prev_digest and prev_digest not in ancestors:
            ancestors.append(prev_digest)

    manifest: dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "stage": stage,
        "budget_point": budget_point,
        "relaxed_caps": bool(relaxed_caps),
        "revision": int(revision),
        "activate_at_clock": int(activate_at_clock),
        "prev_manifest_digest": prev_digest,
        "ancestor_digests": ancestors,
        "tokenizer": PRODUCTION_TOKENIZER,
        "canon_tokenizer": CANON_TOKENIZER,
        "tokenizer_sha256": TOKENIZER_SHA256_HEX,
        "vocab": PRODUCTION_VOCAB,
        "eos": PRODUCTION_EOS,
        "seq_len": PRODUCTION_SEQ_LEN,
        "weight_scale": WEIGHT_SCALE,
        "total_members_discovered": len(discovered),
        "active_members": len(members_out),
        "total_tokens": sum(r["tokens"] for r in members_out),
        "total_docs": sum(r["docs"] for r in members_out),
        "total_blocks": sum(r["n_blocks"] for r in members_out),
        "total_train_blocks": sum(r["train_blocks"] for r in members_out),
        "stage_tokens": int(sched_summary["stage_tokens"]),
        "remaining_stage_tokens": int(sched_summary["remaining_stage_tokens"]),
        "work_budget_carve_tokens": int(sched_summary["work_budget_carve_tokens"]),
        "target_stage_tokens": int(sched_summary["target_stage_tokens"]),
        "shortfall_tokens": int(sched_summary["shortfall_tokens"]),
        "domain_shortfalls": sched_summary["domain_shortfalls"],
        "absent_planned_members": sched_summary["absent_planned_members"],
        "domain_shares": {k: round(v, 8) for k, v in sorted(realized_domains.items())},
        "members": members_out,
        "excluded": excluded,
        "val_contracts": dict(val_contracts or {}),
    }
    if mix_weights_cid_hex:
        manifest["mix_weights_mode"] = "signed_member_weights"
        manifest["mix_weights_cid"] = mix_weights_cid_hex
        manifest["mix_weights_sha256"] = mix_weights_sha_hex
    manifest["manifest_merkle_root"] = compute_manifest_merkle_root(members_out).hex()
    manifest["manifest_sha256"] = manifest_digest(manifest)
    verify_manifest(manifest)
    return manifest


def build_multi_stage_plan(
    canon_root: str | Path,
    *,
    stages: Sequence[tuple[str, int]] | None = None,
    budget_point: str = "5T",
    relaxed_caps: bool = False,
    seed: int = 42,
    include_droppable: bool = True,
    member_filter: Sequence[str] | None = None,
    seal_block_merkle: bool = False,
    merkle_cache_dir: str | Path | None = None,
    allow_planned_late_reservation: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Plan all stages (S1 -> S2 -> S3a -> S3b) carrying consumed traversals across stages (P1-3).

    Returns ``(stage_manifests_by_name, assembler_plan_dict)`` where ``assembler_plan_dict``
    conforms to ``ops/data/corpus10t/canon/assembler.py``'s ``plan.json`` schema so
    ``assembler.assemble(corpus, plan, check_only=True)`` can verify exact quota/cap/S3 parity.
    """
    if stages is None:
        st_map = DEFAULT_STAGE_TOKENS.get(budget_point, DEFAULT_STAGE_TOKENS["5T"])
        stages = [(s, int(st_map[s])) for s in ("S1", "S2", "S3a", "S3b")]
    total_run_tokens = float(sum(tok for _, tok in stages))

    prior_consumed: dict[str, int] = {}
    prior_s3: dict[str, int] = {}
    manifests: dict[str, dict[str, Any]] = {}
    all_members_cfg: dict[str, dict[str, Any]] = {}
    plan_stages: list[dict[str, Any]] = []

    for stage_name, stage_target in stages:
        m = build_stage_manifest(
            canon_root,
            stage=stage_name,
            target_stage_tokens=int(stage_target),
            budget_point=budget_point,
            relaxed_caps=relaxed_caps,
            include_droppable=include_droppable,
            member_filter=member_filter,
            seal_block_merkle=seal_block_merkle,
            merkle_cache_dir=merkle_cache_dir,
            allow_planned_late_reservation=allow_planned_late_reservation,
            prior_consumed_tokens=prior_consumed,
            prior_s3_tokens=prior_s3,
            stage_run_fraction=float(stage_target) / max(1.0, total_run_tokens),
        )
        manifests[stage_name] = m
        non_wb_total = sum(
            int(r["stage_quota_tokens"]) for r in m["members"] if not r.get("is_work_budget", False)
        )
        shares: dict[str, float] = {}
        for r in m["members"]:
            name = r["member"]
            q = int(r["stage_quota_tokens"])
            prior_consumed[name] = prior_consumed.get(name, 0) + q
            if stage_name.upper().startswith("S3"):
                prior_s3[name] = prior_s3.get(name, 0) + q
            all_members_cfg.setdefault(name, {"enabled": True})
            if not r.get("is_work_budget", False) and non_wb_total > 0:
                shares[name] = q / float(non_wb_total)
        plan_stages.append({
            "name": stage_name,
            "tokens": int(m["stage_tokens"]),
            "shares": shares,
        })

    assembler_plan: dict[str, Any] = {
        "seed": int(seed),
        "budget_point": _canonical_budget_point(budget_point),
        "relaxed_caps": bool(relaxed_caps),
        "stages": plan_stages,
        "members": all_members_cfg,
    }
    return manifests, assembler_plan


def build_s1_manifest(
    canon_root: str | Path,
    *,
    stage: str = "S1",
    target_stage_tokens: int = 3_000_000_000_000,
    budget_point: str = "5T",
    relaxed_caps: bool = False,
    revision: int = 0,
    activate_at_clock: int = 0,
    include_droppable: bool = True,
    member_filter: Sequence[str] | None = None,
    val_contracts: Mapping[str, Any] | None = None,
    previous_manifest: Mapping[str, Any] | None = None,
    seal_block_merkle: bool = False,
    merkle_cache_dir: str | Path | None = None,
    allow_planned_late_reservation: bool = True,
    prior_consumed_tokens: Mapping[str, int] | None = None,
    consumed_tokens: Mapping[str, int] | None = None,
    signed_mix_weights_env: bytes | None = None,
    control_pubkey: bytes | None = None,
    expected_binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a cap-enforcing Stage S1 (or named stage) manifest."""
    return build_stage_manifest(
        canon_root,
        stage=stage,
        target_stage_tokens=target_stage_tokens,
        budget_point=budget_point,
        relaxed_caps=relaxed_caps,
        revision=revision,
        activate_at_clock=activate_at_clock,
        include_droppable=include_droppable,
        member_filter=member_filter,
        val_contracts=val_contracts,
        previous_manifest=previous_manifest,
        seal_block_merkle=seal_block_merkle,
        merkle_cache_dir=merkle_cache_dir,
        allow_planned_late_reservation=allow_planned_late_reservation,
        prior_consumed_tokens=prior_consumed_tokens,
        consumed_tokens=consumed_tokens,
        signed_mix_weights_env=signed_mix_weights_env,
        control_pubkey=control_pubkey,
        expected_binding=expected_binding,
    )


def admit_members(
    existing_manifest: Mapping[str, Any],
    canon_root: str | Path,
    *,
    activate_at_clock: int = 0,
    include_droppable: bool = True,
    member_filter: Sequence[str] | None = None,
    seal_block_merkle: bool = False,
    merkle_cache_dir: str | Path | None = None,
    val_contracts: Mapping[str, Any] | None = None,
    consumed_tokens: Mapping[str, int] | None = None,
    prior_consumed_tokens: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Produce revision ``r + 1`` admitting newly sealed members without mutating existing ones.

    Pass ``consumed_tokens`` (per-member tokens already allocated/consumed in the current stage)
    so SWRR ``weight_int`` is re-planned from remaining quotas across ALL members (P1-4),
    eliminating any single-member tail.
    """
    verify_manifest(existing_manifest)
    existing_names = [row["member"] for row in existing_manifest["members"]]
    merged_filter: list[str] | None = None
    if member_filter is not None:
        merged_filter = sorted(set(existing_names) | set(member_filter))
    if prior_consumed_tokens is None:
        prior_consumed_tokens = {
            row["member"]: int(row.get("prior_consumed_tokens", 0))
            for row in existing_manifest["members"]
            if int(row.get("prior_consumed_tokens", 0)) > 0
        }
    return build_stage_manifest(
        canon_root,
        stage=str(existing_manifest["stage"]),
        target_stage_tokens=int(existing_manifest.get("target_stage_tokens", 3_000_000_000_000)),
        budget_point=str(existing_manifest.get("budget_point", "5T")),
        relaxed_caps=bool(existing_manifest.get("relaxed_caps", False)),
        revision=int(existing_manifest["revision"]) + 1,
        activate_at_clock=int(activate_at_clock),
        include_droppable=include_droppable,
        member_filter=merged_filter,
        val_contracts=dict(val_contracts if val_contracts is not None else (existing_manifest.get("val_contracts") or {})),
        previous_manifest=existing_manifest,
        seal_block_merkle=seal_block_merkle,
        merkle_cache_dir=merkle_cache_dir,
        prior_consumed_tokens=prior_consumed_tokens,
        consumed_tokens=consumed_tokens,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or revise a cap-enforcing signed canon manifest")
    ap.add_argument("--canon-root", required=True)
    ap.add_argument("--out", required=True, help="Output manifest JSON path")
    ap.add_argument("--out-signed", default=None, help="Output signed CBOR envelope path")
    ap.add_argument("--stage", default="S1", choices=("S1", "S2", "S3a", "S3b"))
    ap.add_argument("--target-stage-tokens", type=int, default=3_000_000_000_000)
    ap.add_argument("--budget-point", default="5T", choices=("2.5T", "5T", "10T"))
    ap.add_argument("--relaxed-caps", action="store_true")
    ap.add_argument("--previous", default=None)
    ap.add_argument("--activate-at-clock", type=int, default=0)
    ap.add_argument("--exclude-droppable", action="store_true")
    ap.add_argument("--seal-block-merkle", action="store_true")
    ap.add_argument("--merkle-cache-dir", default=None)
    ap.add_argument("--val-contracts", default=None, help="Path to val_contracts.json to embed")
    ap.add_argument("--sign-seed-file", default=None, help="32-byte Ed25519 control-service seed file")
    ap.add_argument("--run-genesis-id", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--lineage-id", default=None)
    ap.add_argument("--member", action="append", default=None)
    args = ap.parse_args(argv)

    val_contracts = json.loads(Path(args.val_contracts).read_text(encoding="utf-8")) if args.val_contracts else None
    if args.previous:
        prev = json.loads(Path(args.previous).read_text(encoding="utf-8"))
        manifest = admit_members(
            prev,
            args.canon_root,
            activate_at_clock=args.activate_at_clock,
            include_droppable=not args.exclude_droppable,
            member_filter=args.member,
            seal_block_merkle=args.seal_block_merkle,
            merkle_cache_dir=args.merkle_cache_dir,
            val_contracts=val_contracts,
        )
    else:
        manifest = build_stage_manifest(
            args.canon_root,
            stage=args.stage,
            target_stage_tokens=args.target_stage_tokens,
            budget_point=args.budget_point,
            relaxed_caps=args.relaxed_caps,
            revision=0,
            activate_at_clock=args.activate_at_clock,
            include_droppable=not args.exclude_droppable,
            member_filter=args.member,
            val_contracts=val_contracts,
            seal_block_merkle=args.seal_block_merkle,
            merkle_cache_dir=args.merkle_cache_dir,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out_path)

    if args.sign_seed_file and args.out_signed:
        if not (args.run_genesis_id and args.run_id and args.lineage_id):
            raise SystemExit("--sign-seed-file requires --run-genesis-id, --run-id, and --lineage-id")
        seed = Path(args.sign_seed_file).read_bytes()
        binding = {
            "run_genesis_id": args.run_genesis_id,
            "run_id": args.run_id,
            "lineage_id": args.lineage_id,
        }
        signed = sign_canon_manifest(manifest, binding=binding, seed=seed)
        sp = Path(args.out_signed)
        sp.parent.mkdir(parents=True, exist_ok=True)
        stmp = sp.with_suffix(sp.suffix + ".tmp")
        stmp.write_bytes(signed)
        stmp.replace(sp)

    print(
        f"wrote {out_path} stage={manifest['stage']} rev={manifest['revision']} "
        f"members={manifest['active_members']} stage_tokens={manifest['stage_tokens']:,} "
        f"shortfall={manifest['shortfall_tokens']:,} sha256={manifest['manifest_sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
