"""Pure-NumPy analytical trunk fragment layout and streaming genesis builder.

Computes the exact trunk parameter names, shapes, merge classes (``rda``, ``avg``,
``router_avg``), and balanced fragment partitions for any approved shape in the
fine-3 shape registry (including ``fine3_p20_e96_k10_f7168`` and
``fine3_p2_e8_k2_d128_cpu``) WITHOUT importing PyTorch or allocating GPU/model
memory.

Can also materialize a real ``trunk-genesis-v1`` directory (``manifest.json`` +
``pub_000.bf16 ... pub_023.bf16``) streaming ONE fragment at a time so even
production-size ``fine3_p20_e96_k10_f7168`` (~2.7 GB total BF16) stays under
~250 MB peak RAM.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mesh.runtime.backbone import csrda_wire as wire
from mesh.runtime.canonical_root import fragment_state_digest, tensor_digest

_FINE3_JSON = Path(__file__).resolve().parents[1] / "spark_native" / "fine3.json"

# Mirror of OPTIMIZED_SHAPE_OVERRIDES without importing torch.
SHAPE_OVERRIDES: dict[str, dict[str, Any]] = {
    "fine3_f7168_k10": {},
    "fine3_p20_e80_k4_f7168": {
        "n_routed_experts": 80,
        "num_experts_per_tok": 4,
        "hybrid_override_pattern": "WEREREREWE*EREREREWE*EREREREWE*ERERE*EWE",
    },
    "fine3_p16_e80_k4_f7680": {
        "n_routed_experts": 80,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 7680,
        "hybrid_override_pattern": "WERERERE*EREREREWE*EREREREWE*EWE",
    },
    "fine3_p14_e96_k4_f7168": {
        "num_experts_per_tok": 4,
        "hybrid_override_pattern": "WEREREREWE*EREREWERERE*EREWE",
    },
    "fine3_p12_e64_k6_f14080": {
        "n_routed_experts": 64,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 14080,
        "hybrid_override_pattern": "WERERERE*EREREWERERE*EWE",
    },
    "fine3_p12_e80_k8_f11008_nosh": {
        "n_routed_experts": 80,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 11008,
        "n_shared_experts": 0,
        "shared_expert_intermediate_size": None,
        "hybrid_override_pattern": "WERERERE*EREREWERERE*EWE",
    },
    "fine3_p20_e96_k10_f7168": {
        "n_routed_experts": 96,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 7168,
        "hybrid_override_pattern": "WEREREREWE*EREREREWE*EREREREWE*ERERE*EWE",
    },
    "fine3_p16_e112_k10_f7168": {
        "n_routed_experts": 112,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 7168,
        "hybrid_override_pattern": "WERERERE*EREWERE*EREWERE*ERE*EWE",
    },
    "fine3_p2_e8_k2_f1024": {
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 1024,
        "shared_expert_intermediate_size": 1024,
        "hybrid_override_pattern": "W*ERE",
    },
    "fine3_p2_e8_k2_d128_cpu": {
        "d_model": 64,
        "vocab_size": 512,
        "n_q_heads": 2,
        "n_kv_heads": 1,
        "head_dim": 32,
        "headdim": 32,
        "gdn2_n_heads": 2,
        "gdn2_head_dim": 32,
        "msa_head_dim": 128,
        "msa_kv_latent_dim": 32,
        "msa_block_size": 128,
        "msa_sparse_topk": 4,
        "moe_latent_dim": 64,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "sliding_window_size": 256,
        "max_seq_len": 4096,
        "hybrid_override_pattern": "W*EWE",
    },
}


def shape_dict(shape_id: str) -> dict[str, Any]:
    if shape_id not in SHAPE_OVERRIDES:
        raise ValueError(f"unsupported shape_id {shape_id!r}; known: {sorted(SHAPE_OVERRIDES)}")
    base = dict(json.loads(_FINE3_JSON.read_text(encoding="utf-8"))["config"])
    base.update(SHAPE_OVERRIDES[shape_id])
    return base


def shape_geometry(shape_id: str) -> dict[str, int]:
    cfg = shape_dict(shape_id)
    pattern = str(cfg["hybrid_override_pattern"])
    n_moe = pattern.count("E")
    n_experts = int(cfg["n_routed_experts"])
    slots = n_moe * n_experts
    blocks = 128 if slots >= 128 else max(1, min(slots, 2))
    return {"layers": n_moe, "experts": n_experts, "B": blocks, "slots": slots}


def _is_router_family(name: str) -> bool:
    return (
        name.endswith("router.gate.weight")
        or name.endswith("router.expert_bias")
        or name.endswith("router.qb_beta")
        or name.startswith("qb_beta.")
    )


def _is_sensitive_name(name: str) -> bool:
    low = str(name)
    if (
        low == "embed.weight"
        or low == "lm_head.weight"
        or low.endswith(".embed.weight")
        or low.endswith(".lm_head.weight")
        or low == "final_norm.weight"
        or low.endswith(".norm.weight")
        or low.endswith("_norm.weight")
        or low.endswith("_norm.bias")
        or ".norm." in low
        or "block_attn_res" in low
        or "logit_scale" in low
        or _is_router_family(low)
        or ".router." in low
        or ".index_" in low
        or low.endswith(".A_log")
        or low.endswith(".dt_bias")
        or low.endswith(".D")
        or ".conv1d." in low
        or ".q_conv1d." in low
        or ".k_conv1d." in low
        or ".v_conv1d." in low
        or ".decay_bias" in low
        or ".erase_bias" in low
        or ".write_bias" in low
        or ".erase_proj." in low
    ):
        return True
    return False


def _is_dense_sensitive(name: str) -> bool:
    from mesh.runtime.gdn2_scalar_names import is_recurrent_core_bulk, is_recurrent_dyn_scalar

    low = str(name)
    return bool(is_recurrent_dyn_scalar(low) or is_recurrent_core_bulk(low))


def analytical_trunk_params(shape_id: str, *, router_family: bool = True) -> list[tuple[str, tuple[int, ...], str]]:
    """Return canonical sorted ``[(name, shape, cls), ...]`` matching fine-3 trunk geometry."""
    cfg = shape_dict(shape_id)
    d = int(cfg["d_model"])
    vocab = int(cfg["vocab_size"])
    pattern = str(cfg["hybrid_override_pattern"])
    n_q = int(cfg["n_q_heads"])
    n_kv = int(cfg["n_kv_heads"])
    hd = int(cfg["head_dim"])
    gdn_h = int(cfg["gdn2_n_heads"])
    gdn_hd = int(cfg["gdn2_head_dim"])
    msa_hd = int(cfg["msa_head_dim"])
    msa_kvl = int(cfg["msa_kv_latent_dim"])
    n_experts = int(cfg["n_routed_experts"])
    n_shared = int(cfg.get("n_shared_experts") or 0)
    shared_ff = int(cfg.get("shared_expert_intermediate_size") or 0)
    moe_latent = int(cfg.get("moe_latent_dim") or d)
    tie_emb = bool(cfg.get("tie_word_embeddings", True))

    raw: list[tuple[str, tuple[int, ...]]] = [
        ("embed.weight", (vocab, d)),
        ("final_norm.weight", (d,)),
    ]
    if not tie_emb:
        raw.append(("lm_head.weight", (vocab, d)))

    for idx, ch in enumerate(pattern):
        pfx = f"layers.{idx}"
        raw.append((f"{pfx}.norm.weight", (d,)))
        if ch == "W":
            raw.extend([
                (f"{pfx}.attn.q_proj.weight", (n_q * hd, d)),
                (f"{pfx}.attn.k_proj.weight", (n_kv * hd, d)),
                (f"{pfx}.attn.v_proj.weight", (n_kv * hd, d)),
                (f"{pfx}.attn.o_proj.weight", (d, n_q * hd)),
                (f"{pfx}.attn.q_norm.weight", (hd,)),
                (f"{pfx}.attn.k_norm.weight", (hd,)),
            ])
        elif ch == "*":
            raw.extend([
                (f"{pfx}.msa.q_proj.weight", (n_q * msa_hd, d)),
                (f"{pfx}.msa.kv_a_proj.weight", (msa_kvl, d)),
                (f"{pfx}.msa.kv_latent_norm.weight", (msa_kvl,)),
                (f"{pfx}.msa.k_b_proj.weight", (n_kv * msa_hd, msa_kvl)),
                (f"{pfx}.msa.v_b_proj.weight", (n_kv * msa_hd, msa_kvl)),
                (f"{pfx}.msa.o_proj.weight", (d, n_q * msa_hd)),
                (f"{pfx}.msa.index_q_proj.weight", (msa_kvl, d)),
                (f"{pfx}.msa.index_k_proj.weight", (msa_kvl, d)),
            ])
        elif ch == "R":
            inner = gdn_h * gdn_hd
            raw.extend([
                (f"{pfx}.rec.in_proj.weight", (3 * inner, d)),
                (f"{pfx}.rec.out_proj.weight", (d, inner)),
                (f"{pfx}.rec.o_norm.weight", (gdn_hd,)),
                (f"{pfx}.rec.q_conv1d.weight", (inner, 4)),
                (f"{pfx}.rec.k_conv1d.weight", (inner, 4)),
                (f"{pfx}.rec.v_conv1d.weight", (inner, 4)),
                (f"{pfx}.rec.A_log", (gdn_h,)),
                (f"{pfx}.rec.dt_bias", (gdn_h,)),
                (f"{pfx}.rec.D", (gdn_h,)),
            ])
        elif ch == "E":
            raw.append((f"{pfx}.moe.router.gate.weight", (n_experts, moe_latent)))
            raw.append((f"{pfx}.moe.router.expert_bias", (n_experts,)))
            if router_family:
                raw.append((f"{pfx}.moe.router.qb_beta", (1,)))
            if moe_latent != d:
                raw.append((f"{pfx}.moe.latent_in.weight", (moe_latent, d)))
                raw.append((f"{pfx}.moe.latent_out.weight", (d, moe_latent)))
            if n_shared > 0 and shared_ff > 0:
                for si in range(n_shared):
                    raw.append((f"{pfx}.moe.shared_experts.{si}.up_proj.weight", (shared_ff, d)))
                    raw.append((f"{pfx}.moe.shared_experts.{si}.down_proj.weight", (d, shared_ff)))

    out: list[tuple[str, tuple[int, ...], str]] = []
    for name, shape in sorted(raw, key=lambda item: item[0]):
        if router_family and _is_router_family(name):
            cls = "router_avg"
        elif _is_sensitive_name(name):
            cls = "avg"
        else:
            cls = "rda"
        out.append((name, shape, cls))
    return out


@dataclass(frozen=True)
class KeySlice:
    key: str
    offset: int
    numel: int
    shape: tuple[int, ...]
    cls: str
    dense: bool = False


@dataclass(frozen=True)
class SyntheticFragmentLayout:
    fragment_id: int
    numel: int
    keys: tuple[KeySlice, ...]
    block_size: int = 4096
    value_bits: int = 4

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(sorted({k.cls for k in self.keys}))

    @property
    def is_router_fragment(self) -> bool:
        return self.classes == ("router_avg",)

    @property
    def key_order(self) -> tuple[str, ...]:
        return tuple(k.key for k in self.keys)

    @property
    def offsets(self) -> tuple[int, ...]:
        return tuple(k.offset for k in self.keys)

    @property
    def numels(self) -> tuple[int, ...]:
        return tuple(k.numel for k in self.keys)

    @property
    def shapes(self) -> tuple[tuple[int, ...], ...]:
        return tuple(k.shape for k in self.keys)

    def class_of(self, key: str) -> str:
        for k in self.keys:
            if k.key == key:
                return k.cls
        raise KeyError(key)

    def keys_for_class(self, cls_name: str) -> tuple[KeySlice, ...]:
        return tuple(k for k in self.keys if k.cls == cls_name)

    def geometry_hash(self, cls_name: str) -> int:
        c_keys = self.keys_for_class(cls_name)
        lane = wire.LANE_NORMAL if cls_name == "rda" else wire.LANE_SENSITIVE
        key_specs = [(k.key, k.numel, lane) for k in c_keys]
        return wire.geometry_hash(
            key_specs, block_size=self.block_size, value_bits=self.value_bits
        )

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "fragment_id": int(self.fragment_id),
            "numel": int(self.numel),
            "keys": [
                {
                    "key": k.key,
                    "offset": int(k.offset),
                    "numel": int(k.numel),
                    "shape": [int(s) for s in k.shape],
                    "cls": k.cls,
                }
                for k in self.keys
            ],
        }

    @classmethod
    def from_manifest_dict(
        cls, d: Mapping[str, Any], *, block_size: int = 4096, value_bits: int = 4
    ) -> "SyntheticFragmentLayout":
        rows = sorted(d["keys"], key=lambda r: int(r["offset"]))
        slices = tuple(
            KeySlice(
                key=str(r["key"]),
                offset=int(r["offset"]),
                numel=int(r["numel"]),
                shape=tuple(int(s) for s in r["shape"]),
                cls=str(r["cls"]),
                dense=_is_dense_sensitive(str(r["key"])),
            )
            for r in rows
        )
        return cls(
            fragment_id=int(d["fragment_id"]),
            numel=int(d["numel"]),
            keys=slices,
            block_size=int(block_size),
            value_bits=int(value_bits),
        )


def build_synthetic_layouts(
    shape_id: str,
    *,
    n_fragments: int = 24,
    router_family: bool = True,
    block_size: int = 4096,
    value_bits: int = 4,
) -> dict[int, SyntheticFragmentLayout]:
    """Partition analytical trunk parameters into ``n_fragments`` balanced layouts."""
    params = analytical_trunk_params(shape_id, router_family=router_family)
    router_items = [(n, sh, c) for n, sh, c in params if c == "router_avg"]
    regular = [(n, sh, c) for n, sh, c in params if c != "router_avg"]

    use_router_frag = bool(router_family and router_items and n_fragments >= 2)
    n_reg = n_fragments - 1 if use_router_frag else n_fragments

    # Split large embed/lm_head along last dim to balance across fragments, matching legacy_trunk_binding.
    # For small CPU shapes that have fewer rda tensors than n_reg (e.g. d128_cpu has 17 rda tensors
    # across 23 regular fragments), also split the largest 2D rda tensors so every regular fragment
    # carries the rda lane just like the production launch shape fine3_p20_e96_k10_f7168 (0..22 =
    # ('avg', 'rda'), 23 = ('router_avg',)).
    rda_items = [(n, sh, c) for n, sh, c in regular if c == "rda"]
    avg_items = [(n, sh, c) for n, sh, c in regular if c != "rda"]

    expanded_rda: list[tuple[str, tuple[int, ...], str]] = list(rda_items)
    while len(expanded_rda) < n_reg:
        # Pick largest 2D rda tensor with cols >= 2 and split in half along last dim
        cand_idx = -1
        cand_size = 0
        for idx_i, (nm, sh, _c) in enumerate(expanded_rda):
            if len(sh) == 2 and sh[1] >= 2 and "::last[" not in nm:
                sz = math.prod(sh)
                if sz > cand_size:
                    cand_size = sz
                    cand_idx = idx_i
        if cand_idx < 0:
            break
        nm, sh, cls_r = expanded_rda.pop(cand_idx)
        need = min(sh[1], max(2, n_reg - len(expanded_rda)))
        chunk = max(1, (sh[1] + need - 1) // need)
        for start in range(0, sh[1], chunk):
            end = min(sh[1], start + chunk)
            expanded_rda.append((f"{nm}::last[{start}:{end}]", (sh[0], end - start), cls_r))

    expanded_avg: list[tuple[str, tuple[int, ...], str]] = []
    for name, shape, cls in avg_items:
        if name in ("embed.weight", "lm_head.weight") and len(shape) == 2 and shape[1] >= n_reg:
            cols = shape[1]
            chunk = max(1, (cols + n_reg - 1) // n_reg)
            for start in range(0, cols, chunk):
                end = min(cols, start + chunk)
                expanded_avg.append((f"{name}::last[{start}:{end}]", (shape[0], end - start), cls))
        else:
            expanded_avg.append((name, shape, cls))

    # Greedy LPT bin-packing by numel, placing rda first so every regular bucket gets >=1 rda key.
    buckets: list[list[tuple[str, tuple[int, ...], str]]] = [[] for _ in range(n_reg)]
    loads = [0] * n_reg
    for item in sorted(expanded_rda, key=lambda x: (-math.prod(x[1]), x[0])):
        empty_rda = [i for i in range(n_reg) if not any(c == "rda" for _, _, c in buckets[i])]
        pool = empty_rda if empty_rda else list(range(n_reg))
        bi = min(pool, key=lambda i: (loads[i], i))
        buckets[bi].append(item)
        loads[bi] += math.prod(item[1])
    for item in sorted(expanded_avg, key=lambda x: (-math.prod(x[1]), x[0])):
        bi = min(range(n_reg), key=lambda i: (loads[i], i))
        buckets[bi].append(item)
        loads[bi] += math.prod(item[1])

    # Ensure every regular bucket has at least 1 key (for small shapes with many fragments).
    for bi in range(n_reg):
        if not buckets[bi]:
            # Split the largest key in the heaviest bucket.
            heaviest = max(range(n_reg), key=lambda i: (len(buckets[i]), loads[i]))
            if len(buckets[heaviest]) > 1:
                moved = buckets[heaviest].pop()
                buckets[bi].append(moved)
                loads[heaviest] -= math.prod(moved[1])
                loads[bi] += math.prod(moved[1])

    layouts: dict[int, SyntheticFragmentLayout] = {}
    for fid in range(n_reg):
        items = sorted(buckets[fid], key=lambda x: x[0])
        if not items:
            # Fallback single dummy scalar if n_fragments > total params
            items = [(f"synthetic.pad.{fid}.weight", (16,), "rda")]
        off = 0
        slices: list[KeySlice] = []
        for name, shape, cls in items:
            n = math.prod(shape)
            slices.append(KeySlice(name, off, n, shape, cls, dense=_is_dense_sensitive(name)))
            off += n
        layouts[fid] = SyntheticFragmentLayout(
            fragment_id=fid, numel=off, keys=tuple(slices), block_size=block_size, value_bits=value_bits
        )

    if use_router_frag:
        fid = n_fragments - 1
        off = 0
        slices = []
        for name, shape, cls in sorted(router_items, key=lambda x: x[0]):
            n = math.prod(shape)
            slices.append(KeySlice(name, off, n, shape, cls, dense=True))
            off += n
        layouts[fid] = SyntheticFragmentLayout(
            fragment_id=fid, numel=off, keys=tuple(slices), block_size=block_size, value_bits=value_bits
        )

    return layouts


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even to bfloat16 (matches torch.bfloat16)
    lsb = (u32 >> 16) & 1
    rounded = u32 + (0x7FFF + lsb)
    bf16 = (rounded >> 16).astype(np.uint16)
    return bf16.tobytes()


def fragment_digest_from_raw_bytes(
    layout: SyntheticFragmentLayout, raw_bytes: bytes, *, is_fp32: bool = False
) -> str:
    """Pure-NumPy bit-exact equivalent of ``publish.publication_digest`` / ``FragmentLayout.digest``."""
    elem_bytes = 4 if is_fp32 else 2
    dtype_str = "torch.float32" if is_fp32 else "torch.bfloat16"
    mv = memoryview(raw_bytes)
    entries: list[tuple[str, str]] = []
    for ks in layout.keys:
        start = ks.offset * elem_bytes
        end = (ks.offset + ks.numel) * elem_bytes
        entries.append((ks.key, tensor_digest(mv[start:end], dtype=dtype_str, shape=ks.shape)))
    return fragment_state_digest(entries)


def write_synthetic_genesis(
    out_dir: str | Path,
    *,
    shape_id: str,
    run_id: str,
    run_epoch: int = 0,
    n_fragments: int = 24,
    H: int = 24,
    router_family: bool = True,
    seed: int = 1337,
    block_size: int = 4096,
    value_bits: int = 4,
    home_map_doc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream-write a real ``trunk-genesis-v1`` directory with bounded memory."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    layouts = build_synthetic_layouts(
        shape_id,
        n_fragments=n_fragments,
        router_family=router_family,
        block_size=block_size,
        value_bits=value_bits,
    )
    digests: dict[str, str] = {}
    layout_dicts: dict[str, dict[str, Any]] = {}
    pub_files: dict[str, str] = {}

    for fid in sorted(layouts):
        lay = layouts[fid]
        is_router_fp32 = lay.is_router_fragment and any(
            k.key.endswith("router.qb_beta") or k.key.startswith("qb_beta.") for k in lay.keys
        )
        rng_seed = int.from_bytes(
            hashlib.blake2b(f"genesis:{seed}:{shape_id}:{fid}".encode(), digest_size=8).digest(), "little"
        )
        rng = np.random.default_rng(rng_seed)
        arr = rng.normal(loc=0.0, scale=0.02, size=lay.numel).astype(np.float32)
        if is_router_fp32:
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        else:
            raw = _f32_to_bf16_bytes(arr)
        fname = f"pub_{fid:03d}.bf16"
        (out / fname).write_bytes(raw)
        digests[str(fid)] = fragment_digest_from_raw_bytes(lay, raw, is_fp32=is_router_fp32)
        layout_dicts[str(fid)] = lay.to_manifest_dict()
        pub_files[str(fid)] = fname
        del arr, raw

    manifest: dict[str, Any] = {
        "schema": "trunk-genesis-v1",
        "origin": {"kind": "compact_export"},
        "run_id": str(run_id),
        "run_epoch": int(run_epoch),
        "fragments": int(n_fragments),
        "H": int(H),
        "block_size": int(block_size),
        "value_bits": int(value_bits),
        "digests": digests,
        "layouts": layout_dicts,
        "pub_files": pub_files,
        "exported_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_version": "synthetic-1k-v1",
    }
    if home_map_doc:
        for k in ("home_map_digest", "home_map"):
            if k in home_map_doc:
                manifest[k] = home_map_doc[k]

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")

    from mesh.runtime.export_init import genesis_identity_sha256
    from ops.a1 import genesis_manifest as gm
    loaded = gm.load_manifest(out)
    genesis_sha = genesis_identity_sha256(loaded)
    return {
        "genesis_dir": str(out),
        "genesis_sha256": genesis_sha,
        "origin": "compact_export",
        "shape_id": shape_id,
        "n_fragments": n_fragments,
        "total_params": sum(lay.numel for lay in layouts.values()),
        "digests": digests,
    }


def load_layouts_from_genesis(genesis_dir: str | Path) -> tuple[dict[int, SyntheticFragmentLayout], dict[int, str], dict[str, Any]]:
    """Load ``(layouts, genesis_digests, manifest_dict)`` without torch."""
    man = json.loads((Path(genesis_dir) / "manifest.json").read_text(encoding="utf-8"))
    bs = int(man.get("block_size", 4096))
    vb = int(man.get("value_bits", 4))
    layouts = {
        int(k): SyntheticFragmentLayout.from_manifest_dict(v, block_size=bs, value_bits=vb)
        for k, v in man["layouts"].items()
    }
    digests = {int(k): str(v) for k, v in man["digests"].items()}
    return layouts, digests, man
