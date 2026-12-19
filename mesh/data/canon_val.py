"""Build and verify sealed ``o200k-d1`` validation sets from real T5 family-level hold-outs.

Fixes every P1-4 finding:
- Draws strictly from the corpus T5 family-level eval split (``t5/<m>.split.npy[.zst]``,
  ``split == 1``), already T4/T5x 13-gram decontaminated and excluded from all ``canon_blocks:1``
  train blocks — NEVER from the last 8 blocks of train files.
- Extracts whole intact documents from ``o200k-d1`` member shards (``*.u32.zst``) via exact
  ``gid -> (shard, piece)`` lookup; zero train/val document cuts.
- Never wraps or silently duplicates windows: fails closed if unique T5 hold-out supply is
  insufficient and asserts 100% unique windows before sealing.
- ``val_primary_s1`` (``layout="primary", packing="none"``) is built genuinely UNPACKED
  (contiguous single-document windows with zero cross-document packing).
- Binds all validation digests into the signed manifest and ``RunObject['canon_corpus']['val_digests']``,
  and enforces fail-closed digest verification in ``verify_and_load_val(..., run_object=...)``.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mesh.data import canon_zstd
from mesh.data.canon_schedule import (
    PRODUCTION_EOS,
    PRODUCTION_SEQ_LEN,
    PRODUCTION_TOKENIZER,
    PRODUCTION_VOCAB,
    verify_manifest,
)
from mesh.data.canon_trust import verify_run_val_artifact
from mesh.data.packed_docs import PackedDocsConfig
from mesh.wire.status import DynError, DynStatus as D
from ops.eval.val_contract import PACKING_NONE, seal, validate_contract, verified_artifacts, verify_bytes

__all__ = [
    "load_t5_eval_gids",
    "extract_t5_member_documents",
    "build_t5_val_set",
    "verify_and_load_val",
]

_MEMBER_MASK = (1 << 40) - 1


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _find_t5_split_path(member: str, t5_dirs: Sequence[Path]) -> tuple[Path, bool]:
    for d in t5_dirs:
        p = d / f"{member}.split.npy"
        if p.is_file():
            return p, False
        pz = d / f"{member}.split.npy.zst"
        if pz.is_file():
            return pz, True
    raise FileNotFoundError(f"T5 split file for member {member!r} not found in {[str(d) for d in t5_dirs]}")


def _find_o200k_member_dir(member: str, o200k_roots: Sequence[Path]) -> Path | None:
    for r in o200k_roots:
        cand = r / member
        if cand.is_dir() and (cand / f"{member}.shards.json").is_file():
            return cand
    return None


def load_t5_eval_gids(
    member: str,
    t5_dirs: Sequence[str | Path],
    *,
    t5_report: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Load T5 family-level ``split == 1`` eval ``(gids, families, split_sha256)`` for ``member``."""
    dirs = [Path(d) for d in t5_dirs]
    path, is_zst = _find_t5_split_path(member, dirs)
    raw = path.read_bytes()
    if is_zst:
        raw = canon_zstd.decompress(raw)
    split_sha = _sha256_bytes(raw)
    if t5_report is not None:
        expected = (t5_report.get("outputs") or {}).get(member)
        if expected and split_sha != expected:
            raise DynError(
                D.REFUSED_DIGEST,
                f"T5 split {member!r} SHA-256 {split_sha[:16]} != report {str(expected)[:16]}",
            )
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    eval_mask = arr["split"] == 1
    gids = np.asarray(arr["gid"][eval_mask], dtype=np.uint64)
    fams = np.asarray(arr["family"][eval_mask], dtype=np.uint64)
    return gids, fams, split_sha


def _load_shard_catalog(member_dir: Path, member: str) -> list[dict[str, Any]]:
    cat_path = member_dir / f"{member}.shards.json"
    doc = json.loads(cat_path.read_text(encoding="utf-8"))
    if isinstance(doc, list):
        return doc
    if isinstance(doc, dict):
        if "shards" in doc:
            return list(doc["shards"])
        if "files" in doc:
            return list(doc["files"])
    raise ValueError(f"unsupported shards.json schema in {cat_path}")


def extract_t5_member_documents(
    member: str,
    *,
    t5_dirs: Sequence[str | Path],
    o200k_roots: Sequence[str | Path],
    min_tokens: int,
    max_docs: int = 10_000,
    seed: int = 20261207,
    t5_report: Mapping[str, Any] | None = None,
    min_doc_len: int = 2,
    max_shards: int | None = None,
) -> tuple[list[tuple[np.ndarray, int, int]], dict[str, Any]]:
    """Extract intact ``o200k-d1`` T5 ``split == 1`` documents directly from raw member shards.

    Returns ``([(tokens_with_eos, gid, family), ...], metadata_dict)``.
    """
    member_dir = _find_o200k_member_dir(member, [Path(r) for r in o200k_roots])
    if member_dir is None:
        raise FileNotFoundError(f"o200k shard directory for {member!r} not found")
    eval_gids, eval_fams, split_sha = load_t5_eval_gids(member, t5_dirs, t5_report=t5_report)
    if eval_gids.size == 0:
        raise ValueError(f"{member}: T5 split contains 0 eval documents")

    eval_pieces = (eval_gids & np.uint64(_MEMBER_MASK)).astype(np.int64)
    order = np.argsort(eval_pieces)
    eval_pieces = eval_pieces[order]
    eval_gids = eval_gids[order]
    eval_fams = eval_fams[order]

    shards = _load_shard_catalog(member_dir, member)
    cum_docs: list[int] = []
    acc = 0
    for sh in shards:
        acc += int(sh.get("n_docs", sh.get("docs", 0)))
        cum_docs.append(acc)

    # Group eval pieces by owning shard
    shard_to_indices: dict[int, list[int]] = {}
    for i, piece in enumerate(eval_pieces.tolist()):
        s_idx = bisect.bisect_right(cum_docs, piece)
        if 0 <= s_idx < len(shards):
            shard_to_indices.setdefault(s_idx, []).append(i)

    rng = np.random.Generator(np.random.PCG64(seed))
    shard_ids = sorted(shard_to_indices.keys())
    rng.shuffle(shard_ids)

    docs_out: list[tuple[np.ndarray, int, int]] = []
    families_seen: set[int] = set()
    total_toks = 0
    shards_read = 0

    for s_idx in shard_ids:
        if total_toks >= min_tokens or len(docs_out) >= max_docs:
            break
        if max_shards is not None and shards_read >= max_shards:
            break
        sh = shards[s_idx]
        sh_name = str(sh.get("name", sh.get("file", f"{member}-{s_idx:06d}.u32.zst")))
        sh_path = member_dir / sh_name
        if not sh_path.is_file():
            continue
        raw_zst = sh_path.read_bytes()
        raw = canon_zstd.decompress(raw_zst) if sh_name.endswith(".zst") else raw_zst
        expected_raw_sha = sh.get("sha256_raw")
        if expected_raw_sha and _sha256_bytes(raw) != expected_raw_sha:
            raise DynError(D.REFUSED_DIGEST, f"shard {sh_path} sha256_raw mismatch")
        toks = np.frombuffer(raw, dtype="<u4")
        if toks.size and int(toks.max()) >= PRODUCTION_VOCAB:
            raise DynError(D.REFUSED_DIGEST, f"shard {sh_path} contains token >= {PRODUCTION_VOCAB}")
        eos_pos = np.flatnonzero(toks == PRODUCTION_EOS)
        base_piece = cum_docs[s_idx - 1] if s_idx > 0 else 0
        shards_read += 1

        want_list = shard_to_indices[s_idx]
        rng.shuffle(want_list)
        for idx in want_list:
            local_p = int(eval_pieces[idx]) - base_piece
            if not (0 <= local_p < eos_pos.size):
                continue
            start = 0 if local_p == 0 else int(eos_pos[local_p - 1]) + 1
            end = int(eos_pos[local_p]) + 1  # inclusive of trailing EOS
            if end - start < min_doc_len:
                continue
            seg = toks[start:end].copy()
            gid = int(eval_gids[idx])
            fam = int(eval_fams[idx])
            docs_out.append((seg, gid, fam))
            families_seen.add(fam)
            total_toks += int(seg.size)
            if total_toks >= min_tokens or len(docs_out) >= max_docs:
                break

    meta = {
        "member": member,
        "t5_split_sha256": split_sha,
        "t5_eval_docs_total": int(eval_gids.size),
        "t5_eval_families_sampled": len(families_seen),
        "docs_extracted": len(docs_out),
        "tokens_extracted": total_toks,
        "shards_read": shards_read,
    }
    return docs_out, meta


def _build_packed_windows(
    member: str,
    docs: list[tuple[np.ndarray, int, int]],
    *,
    n_windows: int,
    seq_len: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Pack intact T5 hold-out documents into ``n_windows`` unique ``seq_len + 1`` windows (NEVER wraps)."""
    window_len = seq_len + 1
    pieces: list[tuple[np.ndarray, int, int]] = []
    for seg, gid, fam in docs:
        pos = 0
        while pos < seg.size:
            take = min(window_len, seg.size - pos)
            if take > 1:
                pieces.append((seg[pos : pos + take], gid, fam))
            pos += take

    out = np.empty((n_windows, window_len), dtype="<u4")
    prov: list[dict[str, Any]] = []
    for wi in range(n_windows):
        if not pieces:
            raise ValueError(
                f"{member}: exhausted unique T5 hold-out documents at window {wi}/{n_windows} (wrapping forbidden)"
            )
        buf = np.full(window_len, PRODUCTION_EOS, dtype="<u4")
        pos = 0
        first_gid = -1
        first_fam = -1
        while pos < window_len and pieces:
            rem = window_len - pos
            best_i = -1
            best_len = -1
            for i, (seg, _gid, _fam) in enumerate(pieces[:256]):
                if seg.size <= rem and seg.size > best_len:
                    best_len = seg.size
                    best_i = i
                    if best_len == rem:
                        break
            if best_i == -1:
                if pos == 0:
                    seg, gid, fam = pieces.pop(0)
                    buf[:] = seg[:window_len]
                    first_gid, first_fam = gid, fam
                    pos = window_len
                break
            seg, gid, fam = pieces.pop(best_i)
            if first_gid < 0:
                first_gid, first_fam = gid, fam
            buf[pos : pos + seg.size] = seg
            pos += seg.size
        out[wi] = buf
        prov.append({"source": member, "gid": first_gid, "family": first_fam, "t5_split": 1})
    return out, prov


def _build_unpacked_primary_windows(
    member: str,
    docs: list[tuple[np.ndarray, int, int]],
    *,
    n_windows: int,
    seq_len: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build genuinely UNPACKED ``primary`` windows (contiguous single-document slices, zero cross-doc packing)."""
    window_len = seq_len + 1
    out = np.empty((n_windows, window_len), dtype="<u4")
    prov: list[dict[str, Any]] = []
    wi = 0
    for seg, gid, fam in docs:
        if seg.size < window_len:
            continue
        # Take at most one contiguous non-overlapping slice per document (or multiple distinct chunks if huge)
        pos = 0
        while pos + window_len <= seg.size and wi < n_windows:
            win = seg[pos : pos + window_len]
            # Confirm no internal EOS before the last token -> genuine single-document unpacked window!
            if int((win[:-1] == PRODUCTION_EOS).sum()) == 0:
                out[wi] = win
                prov.append({"source": member, "gid": gid, "family": fam, "offset": pos, "t5_split": 1})
                wi += 1
            pos += window_len
        if wi >= n_windows:
            break
    if wi < n_windows:
        raise ValueError(
            f"{member}: insufficient long (>= {window_len} tok) T5 hold-out docs for unpacked primary "
            f"({wi} < {n_windows}; wrapping/packing forbidden)"
        )
    return out, prov


def required_windows_for_ci(std_nats: float, *, half_width_nats: float = 0.02, z: float = 1.96) -> int:
    """Minimum number of independent validation windows so 95% CI half-width <= ``half_width_nats``."""
    return max(1, int(math.ceil((z * float(std_nats) / float(half_width_nats)) ** 2)))


def verify_decontam_against_sidecars(
    canon_root: str | Path,
    manifest: Mapping[str, Any],
    holdout_gids_by_member: Mapping[str, set[int]],
    *,
    max_sidecars_per_member: int | None = None,
) -> dict[str, Any]:
    """Check actual gid disjointness between held-out val docs and served ``canon_blocks:1`` sidecars (P1-5)."""
    root = Path(canon_root)
    by_name = {str(r["member"]): r for r in manifest["members"]}
    checked_members = 0
    checked_sidecars = 0
    leaked: list[dict[str, Any]] = []
    for member, gids in sorted(holdout_gids_by_member.items()):
        if not gids:
            continue
        row = by_name.get(member)
        if row is None:
            continue
        gdir = root / str(row["gen_dir"])
        if not (gdir / "index.json").is_file():
            p2 = root / "blocks" / member
            if p2.exists() and (p2.resolve() / "index.json").is_file():
                gdir = p2.resolve()
            else:
                continue
        idx = json.loads((gdir / "index.json").read_text(encoding="utf-8"))
        files = list(idx.get("files") or [])
        if max_sidecars_per_member is not None:
            files = files[: int(max_sidecars_per_member)]
        gid_arr = np.fromiter(gids, dtype=np.uint64)
        checked_members += 1
        for fmeta in files:
            sp = gdir / str(fmeta["sidecar"])
            if not sp.is_file():
                continue
            with np.load(sp, allow_pickle=False) as z:
                served_gids = z["e_gid"]
                overlap = np.intersect1d(gid_arr, served_gids)
                if overlap.size > 0:
                    leaked.append({"member": member, "sidecar": str(fmeta["sidecar"]), "overlap_gids": [int(x) for x in overlap[:16]]})
            checked_sidecars += 1
    return {
        "verified": checked_members > 0 and len(leaked) == 0,
        "checked_members": checked_members,
        "checked_sidecars": checked_sidecars,
        "leaked_count": len(leaked),
        "leaked_samples": leaked[:16],
    }


def build_t5_val_set(
    manifest_path: str | Path,
    *,
    t5_dirs: Sequence[str | Path],
    o200k_roots: Sequence[str | Path],
    out_dir: str | Path,
    base_url: str,
    t5_report_path: str | Path | None = None,
    canon_root: str | Path | None = None,
    name: str = "val_mix_s1",
    seq_len: int = PRODUCTION_SEQ_LEN,
    n_windows: int = 4096,
    seed: int = 20261207,
    layout: str = "long_set",
    batch_size: int = 1,
    packed: bool = True,
    max_shards_per_member: int | None = None,
    max_decontam_sidecars_per_member: int | None = None,
) -> dict[str, Any]:
    """Build a T5 family-level hold-out validation set with zero window duplication and strict sealing."""
    if layout == "primary" and packed:
        raise ValueError("primary validation layout MUST be unpacked (packed=False)")

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    verify_manifest(manifest)

    t5_report = None
    t5_report_sha = ""
    if t5_report_path is not None and Path(t5_report_path).is_file():
        rep_raw = Path(t5_report_path).read_bytes()
        t5_report_sha = _sha256_bytes(rep_raw)
        t5_report = json.loads(rep_raw.decode("utf-8"))

    o200k_paths = [Path(r) for r in o200k_roots]
    t5_paths = [Path(d) for d in t5_dirs]

    # Select active manifest members that have both T5 split files and o200k raw shards available.
    avail_members: list[dict[str, Any]] = []
    skipped_members: list[str] = []
    for row in manifest["members"]:
        m_name = str(row["member"])
        try:
            _find_t5_split_path(m_name, t5_paths)
        except FileNotFoundError:
            skipped_members.append(m_name)
            continue
        if _find_o200k_member_dir(m_name, o200k_paths) is None:
            skipped_members.append(m_name)
            continue
        avail_members.append(row)

    if not avail_members:
        raise ValueError("no active manifest members have both T5 splits and o200k shards available")

    total_w = sum(int(m["weight_int"]) for m in avail_members)
    shares = {str(m["member"]): int(m["weight_int"]) / total_w for m in avail_members}

    # Largest-remainder window allocation across available T5 members
    raw_counts = {m: shares[m] * n_windows for m in shares}
    counts = {m: int(math.floor(v)) for m, v in raw_counts.items()}
    rem = n_windows - sum(counts.values())
    for m in sorted(raw_counts, key=lambda k: (raw_counts[k] - counts[k], k), reverse=True)[:rem]:
        counts[m] += 1

    window_len = seq_len + 1
    pools: list[np.ndarray] = []
    prov: list[dict[str, Any]] = []
    t5_member_meta: dict[str, Any] = {}
    actual_counts: dict[str, int] = {}
    unmet_primary = 0
    long_doc_donors: list[tuple[str, list[tuple[np.ndarray, int, int]]]] = []

    for idx, m_row in enumerate(avail_members):
        m_name = str(m_row["member"])
        cnt = counts[m_name]
        if cnt <= 0:
            continue
        # Request generous unique token budget so we NEVER wrap or run dry (especially for unpacked primary)
        need_tokens = cnt * window_len * (4 if not packed else 2)
        min_doc_len = window_len if not packed else 2
        docs, meta = extract_t5_member_documents(
            m_name,
            t5_dirs=t5_paths,
            o200k_roots=o200k_paths,
            min_tokens=need_tokens,
            seed=seed * 1009 + idx,
            t5_report=t5_report,
            min_doc_len=min_doc_len,
            max_shards=max_shards_per_member,
        )
        if packed:
            wins, p_rows = _build_packed_windows(m_name, docs, n_windows=cnt, seq_len=seq_len)
            pools.append(wins)
            prov.extend(p_rows)
            actual_counts[m_name] = cnt
            t5_member_meta[m_name] = meta
        else:
            # For unpacked primary windows, count how many genuine long (>= window_len) windows exist
            avail_wins: list[tuple[np.ndarray, dict[str, Any]]] = []
            for seg, gid, fam in docs:
                if seg.size < window_len:
                    continue
                pos = 0
                while pos + window_len <= seg.size:
                    win = seg[pos : pos + window_len]
                    if int((win[:-1] == PRODUCTION_EOS).sum()) == 0:
                        avail_wins.append((win, {"source": m_name, "gid": gid, "family": fam, "offset": pos, "t5_split": 1}))
                    pos += window_len
            take = min(cnt, len(avail_wins))
            if take > 0:
                pools.append(np.stack([w for w, _ in avail_wins[:take]], axis=0))
                prov.extend([p for _, p in avail_wins[:take]])
                actual_counts[m_name] = take
                t5_member_meta[m_name] = meta
            if take < cnt:
                unmet_primary += cnt - take
            if len(avail_wins) > take:
                long_doc_donors.append((m_name, [(w, p["gid"], p["family"]) for w, p in avail_wins[take:]]))

    if not packed and unmet_primary > 0:
        # Fill remaining unpacked primary windows ONLY from unused genuine long T5 hold-out windows (zero wrapping!)
        for m_name, extras in long_doc_donors:
            if unmet_primary <= 0:
                break
            take = min(unmet_primary, len(extras))
            pools.append(np.stack([w for w, _, _ in extras[:take]], axis=0))
            prov.extend([
                {"source": m_name, "gid": gid, "family": fam, "offset": 0, "t5_split": 1, "reallocated": True}
                for _, gid, fam in extras[:take]
            ])
            actual_counts[m_name] = actual_counts.get(m_name, 0) + take
            unmet_primary -= take
        if unmet_primary > 0:
            raise ValueError(
                f"insufficient long (>= {window_len} tok) unique T5 hold-out docs for unpacked primary "
                f"(short by {unmet_primary} windows; wrapping/packing forbidden)"
            )

    allw = np.concatenate(pools, axis=0)
    if allw.shape[0] != n_windows:
        raise ValueError(f"built {allw.shape[0]} windows != requested {n_windows}")

    # Hard uniqueness gate: ZERO duplicate windows allowed!
    hashes = {hashlib.sha256(allw[i].tobytes()).digest() for i in range(allw.shape[0])}
    if len(hashes) != allw.shape[0]:
        raise ValueError(f"duplicate windows detected: {allw.shape[0] - len(hashes)} duplicates (forbidden)")

    if int(allw.max()) >= PRODUCTION_VOCAB:
        raise ValueError(f"val token id {int(allw.max())} >= vocab {PRODUCTION_VOCAB}")

    perm = np.random.Generator(np.random.PCG64(seed)).permutation(allw.shape[0])
    allw = allw[perm]
    prov = [prov[i] for i in perm]

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    bin_path = out_root / f"{name}.u32.bin"
    allw.astype("<u4").tofile(bin_path)
    bin_bytes = bin_path.read_bytes()
    sha = _sha256_bytes(bin_bytes)

    # P1-5: Real gid intersection check against served canon_blocks:1 sidecars (never hardcoded True!)
    holdout_gids_by_member: dict[str, set[int]] = {}
    for p_entry in prov:
        m_k = str(p_entry.get("member", ""))
        g_list = p_entry.get("gids")
        if g_list:
            holdout_gids_by_member.setdefault(m_k, set()).update(int(x) for x in g_list)
        elif "gid" in p_entry:
            holdout_gids_by_member.setdefault(m_k, set()).add(int(p_entry["gid"]))
    if canon_root is not None:
        decontam_report = verify_decontam_against_sidecars(
            canon_root,
            manifest,
            holdout_gids_by_member,
            max_sidecars_per_member=max_decontam_sidecars_per_member,
        )
        if decontam_report["leaked_count"] > 0:
            raise ValueError(
                f"T5 holdout decontamination failed: {decontam_report['leaked_count']} sidecar overlaps "
                f"({decontam_report['leaked_samples'][:3]})"
            )
        decontam_ok = bool(decontam_report["verified"])
    else:
        decontam_report = {"verified": False, "checked_members": 0, "checked_sidecars": 0, "leaked_count": 0}
        decontam_ok = False

    sidecar = {
        "schema": "val_mix:1",
        "holdout_source": "canon_t5_family_holdout",
        "decontam_verified": decontam_ok,
        "decontam_report": decontam_report,
        "t5_report_sha256": t5_report_sha,
        "tokenizer": PRODUCTION_TOKENIZER,
        "vocab": PRODUCTION_VOCAB,
        "eos": PRODUCTION_EOS,
        "manifest_sha256": str(manifest["manifest_sha256"]),
        "manifest_revision": int(manifest["revision"]),
        "seq_len": int(seq_len),
        "window_tokens": int(window_len),
        "n_windows": int(allw.shape[0]),
        "unique_windows": len(hashes),
        "packed": bool(packed),
        "seed": int(seed),
        "shares": shares,
        "counts": actual_counts,
        "t5_members": t5_member_meta,
        "skipped_members_no_o200k_shards": skipped_members,
        "sha256": sha,
        "bytes": len(bin_bytes),
        "windows": prov,
        "eos_per_window_mean": float((allw == PRODUCTION_EOS).sum(axis=1).mean()),
        "internal_eos_before_end_total": int((allw[:, :-1] == PRODUCTION_EOS).sum()),
    }
    side_path = Path(str(bin_path) + ".json")
    side_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    packing_cfg: Any = (
        PACKING_NONE
        if not packed
        else PackedDocsConfig(enabled=True, eos_id=PRODUCTION_EOS).as_dict()
    )
    url = f"{base_url.rstrip('/')}/{bin_path.name}"
    contract = seal(bin_path, url, seq_len=seq_len, packing=packing_cfg, layout=layout, batch_size=batch_size)
    return contract


def verify_and_load_val(
    contract: Mapping[str, Any],
    cache_dir: str | Path,
    *,
    run_object: Mapping[str, Any] | None = None,
    name: str | None = None,
) -> tuple[Path, list[str]]:
    """Fail-closed download/load, SHA-256 + vocab check, AND signed ``RunObject`` val-digest gate."""
    validate_contract(contract)
    bin_path, sources = verified_artifacts(contract, Path(cache_dir))
    side_path = bin_path.with_suffix(".json")
    verify_bytes(contract, bin_path.read_bytes(), side_path.read_bytes())

    # Production trainer gate: refuse any val file whose digest differs from the signed RunObject!
    if run_object is not None:
        if not name:
            raise DynError(D.REFUSED_BINDING, "validation set name required for RunObject digest verification")
        verify_run_val_artifact(run_object, name, bin_path, side_path)

    arr = np.memmap(bin_path, dtype="<u4", mode="r")
    expected_tokens = int(contract["n_windows"]) * (int(contract["seq_len"]) + 1)
    if arr.size != expected_tokens:
        raise DynError(D.REFUSED_DIGEST, f"val token count {arr.size} != {expected_tokens}")
    if arr.size and int(arr.max()) >= PRODUCTION_VOCAB:
        raise DynError(D.REFUSED_DIGEST, f"val file contains token id {int(arr.max())} >= {PRODUCTION_VOCAB}")
    return bin_path, sources


class CanonValGate:
    """Production trainer hold-out validation gate wired into ``NativeRankHost`` (P1-5).

    Fetches and fail-closed verifies pinned T5 hold-out validation artifacts from the
    authenticated canon block server against ``RunObject['canon_corpus']['val_digests']``,
    then evaluates forward-only cross-entropy loss inside the real training loop.
    """

    def __init__(
        self,
        *,
        run_object: Mapping[str, Any],
        participant_id: str,
        http_client: Any,
        cache_dir: str | Path,
    ) -> None:
        import logging as _logging
        from mesh.data.canon_stream import _ensure_canon_logger

        self._log = _logging.getLogger(__name__)
        _ensure_canon_logger(self._log)
        self.run_object = dict(run_object)
        self.pid = str(participant_id)
        self._http_client = http_client
        self._cache_dir = Path(cache_dir)
        policy = self.run_object.get("canon_corpus") or {}
        self.eval_every_steps = int(policy.get("eval_every_steps", 0))
        self.eval_windows_per_node = int(policy.get("eval_windows_per_node", 32))
        self.verified: dict[str, tuple[Path, dict[str, Any]]] = {}
        self._last_eval_step = -1
        # Deterministic shard offset per participant so fleet nodes cover disjoint windows
        self._window_offset = int(self.pid[:8], 16) if len(self.pid) >= 8 else 0
        self.history: list[dict[str, Any]] = []
        self.eval_failures = 0
        self._try_fetch_verified(at_mount=True)

    def _try_fetch_verified(self, *, at_mount: bool = False) -> bool:
        if self.verified:
            return True
        from mesh.data.canon_stream import verify_and_fetch_val_artifacts
        try:
            self.verified = verify_and_fetch_val_artifacts(self._http_client, self.run_object, self._cache_dir)
            return bool(self.verified)
        except Exception as exc:
            self._log.warning(
                "CANON_VAL_FETCH_DEFERRED pid=%s at_mount=%s error=%s (will retry on eval step)",
                self.pid[:12],
                at_mount,
                exc,
            )
            return False

    def maybe_eval(self, execution: Any) -> list[dict[str, Any]]:
        """Run hold-out eval every ``eval_every_steps`` optimizer steps (NEVER at step 1 / opening).

        Any evaluation or artifact-fetch fault is logged and skipped — never kills the learner (H4).
        """
        if self.eval_every_steps <= 0:
            return []
        try:
            steps = int(execution._steps())
        except Exception as exc:
            self.eval_failures += 1
            self._log.warning("CANON_VAL_EVAL_FAULT pid=%s name=* step=-1 error=%s", self.pid[:12], exc)
            return []
        if steps <= 0 or steps <= self._last_eval_step:
            return []
        if steps % self.eval_every_steps != 0:
            return []
        self._last_eval_step = steps
        if not self._try_fetch_verified(at_mount=False):
            self.eval_failures += 1
            self._log.warning(
                "CANON_VAL_EVAL_FAULT pid=%s name=* step=%d error=val artifacts unavailable (skipping eval)",
                self.pid[:12],
                steps,
            )
            return []
        results: list[dict[str, Any]] = []
        for name, (bin_path, side_doc) in sorted(self.verified.items()):
            seq_len = int(side_doc.get("seq_len", PRODUCTION_SEQ_LEN))
            try:
                res = execution.eval_validation(
                    bin_path,
                    seq_len=seq_len,
                    max_windows=self.eval_windows_per_node,
                    window_offset=self._window_offset,
                )
            except Exception as exc:
                self.eval_failures += 1
                self._log.warning(
                    "CANON_VAL_EVAL_FAULT pid=%s name=%s step=%d error=%s (skipping eval; training continues)",
                    self.pid[:12],
                    name,
                    steps,
                    exc,
                )
                continue
            if res is None:
                continue
            res["name"] = name
            res["sha256"] = str(side_doc.get("sha256", ""))
            res["decontam_verified"] = bool(side_doc.get("decontam_verified", False))
            res["participant_id"] = self.pid
            self.history.append(res)
            results.append(res)
            self._log.info(
                "CANON_VAL_EVAL pid=%s name=%s step=%d windows=%d/%d mean_loss=%.6f "
                "std=%.6f ci95_hw=%.6f eval_tok_s=%.1f decontam=%s sha256=%s",
                self.pid[:12],
                name,
                res["step"],
                res["n_windows"],
                res["total_windows_in_set"],
                res["mean_loss"],
                res["std_loss"],
                res["ci95_half_width"],
                res["eval_tok_s"],
                res["decontam_verified"],
                res["sha256"][:16],
            )
        return results


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build sealed o200k-d1 T5 family hold-out validation sets")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--t5-dir", action="append", required=True, help="Directory holding <m>.split.npy[.zst] (repeatable)")
    ap.add_argument("--o200k-root", action="append", required=True, help="Root holding <m>/<m>.shards.json (repeatable)")
    ap.add_argument("--t5-report", default=None, help="Path to t5/report.json for split digest binding")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--canon-root", default=None, help="Served canon_blocks:1 root for real sidecar decontam check")
    ap.add_argument("--seq-len", type=int, default=PRODUCTION_SEQ_LEN)
    ap.add_argument("--val-mix-windows", type=int, default=4096)
    ap.add_argument("--val-primary-windows", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args(argv)

    mix_contract = build_t5_val_set(
        args.manifest,
        t5_dirs=args.t5_dir,
        o200k_roots=args.o200k_root,
        t5_report_path=args.t5_report,
        canon_root=args.canon_root,
        out_dir=args.out_dir,
        base_url=args.base_url,
        name="val_mix_s1",
        seq_len=args.seq_len,
        n_windows=args.val_mix_windows,
        seed=args.seed,
        layout="long_set",
        batch_size=1,
        packed=True,
    )
    primary_contract = build_t5_val_set(
        args.manifest,
        t5_dirs=args.t5_dir,
        o200k_roots=args.o200k_root,
        t5_report_path=args.t5_report,
        out_dir=args.out_dir,
        base_url=args.base_url,
        name="val_primary_s1",
        seq_len=args.seq_len,
        n_windows=args.val_primary_windows,
        seed=args.seed + 1,
        layout="primary",
        batch_size=1,
        packed=False,
    )
    contracts = {"val_mix_s1": mix_contract, "val_primary_s1": primary_contract}
    out_contracts = Path(args.out_dir) / "val_contracts.json"
    out_contracts.write_text(json.dumps(contracts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"wrote {out_contracts}: val_mix_s1={mix_contract['sha256'][:16]}... "
        f"val_primary_s1={primary_contract['sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
