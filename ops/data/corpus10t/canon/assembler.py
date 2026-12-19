"""Deterministic assembler: canonical blocks + a stage plan -> the exact training order (published; numpy + zstandard).

Usage:  python assembler.py --corpus ROOT --plan plan.json --out ORDER_DIR [--check-only]
        (ROOT holds blocks/<member>/; see blockfmt.py). ``reader.py`` streams tokens in the produced order.

Model (DATA_MIX_PLAN v8.11 sections 5 and 6.2; CORPUS_MASTER section 4):
  * Each canonical document d of member m has a per-epoch rate c_d (default 1): a stratum rule (label/class
    match) sets c_d; a per-WORK budget (esoteric / minds tiers) sets a per-RUN exposure x_d from the builder's frozen
    generator weights (fallback: max(1, E / n_translations)), reconciled against the tier budget and the per-work cap
    on repeated tokens (see global_work_budgets); c_d = 0 drops the doc.
  * Member epochs E_m = (sum over stages of share x stage tokens) / (one epoch's tokens = sum_d c_d * len_d).
    Work-budget members use one epoch spanning the run (c_d = x_d) and take a run-uniform share.
  * Epoch e of member m, stratum k = ceil(c_d): the stratum's block groups (a group = a long document's continuation
    blocks + the block holding its final chunk) are laid out in k back-to-back passes, each a separate permutation
    pi(H(seed, m, e, k, j)) repaired against every group's previous traversal. A document takes floor(c_d) of the
    k passes, plus one more when fmix64(gid ^ H(seed, "frac", m, e)) / 2^64 < frac(c_d); which passes is rotated by
    fmix64(gid ^ H(seed, "passrot", m, e)) mod k, so the passes of a fractional stratum have equal expected length.
  * Seam rule (generalised to every pass boundary): with u = a group's position in its pass and d the passes since
    its previous appearance, each new pass is swap-repaired until d - u_prev + u_next >= floor + margin (floor 0.1
    pass for k = 1 = 10% of the epoch, plus the literal rule on group extents: nothing reaching into the last 10% of
    epoch e may start in the first 10% of e+1, for every stratum with k <= 4; floor 0.5 pass = 1/(2k) of the
    epoch for k >= 2). Acceptance is decided on the REALISED order: the literal rule on block extents (seam_check)
    and the document gaps (spacing_report); construction leftovers are only reported.
  * Inside an epoch the strata streams are merged by token-proportional virtual time; inside a block the document
    order is rotated by H(seed, m, e, group) mod n_docs (the same in every pass of the epoch) (group order is preserved).
  * Across members, the reader merges member streams by token-weighted virtual time per stage (vt = emitted /
    quota), so any window deviates from the stage shares by about one document per member.
  * Checks before writing: per-doc exposure <= cap (family totals too) unless the member is cap-exempt; spacing:
    for every document, consecutive traversal starts must be >= g tokens apart in its member's stream
    (g = 10% of the epoch, 1/(2k) for k-pass strata); min and p1 gaps are reported; a breach fails the run.
Everything is a pure function of (corpus sidecars, plan, seed); identical inputs give byte-identical outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    from .blockfmt import MemberBlocks
except ImportError:                                   # run as a script next to blockfmt.py
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from blockfmt import MemberBlocks  # type: ignore

ORDER_FORMAT = "canon_order:1"
_U64 = np.uint64


def H(*parts: Any) -> int:
    enc = "\x1f".join(f"{type(p).__name__}:{p}" for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(enc).digest()[:8], "little")


def fmix64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=_U64).copy()
    x ^= x >> _U64(33)
    x *= _U64(0xFF51AFD7ED558CCD)
    x ^= x >> _U64(33)
    x *= _U64(0xC4CEB9FE1A85EC53)
    x ^= x >> _U64(33)
    return x


def perm(n: int, *parts: Any) -> np.ndarray:
    return np.random.Generator(np.random.PCG64(H(*parts))).permutation(int(n))


# --------------------------------------------------------------------------- default repetition table (CORPUS_MASTER s4)

DEFAULT_REPETITION: dict[str, Any] = {
    "source": "reports/next_model/CORPUS_MASTER.md section 4 (verified 2026-10-09); owner decisions 2026-10-09",
    # (base cap, v8 relaxed cap) per member; patterns end with * for prefixes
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
    "cap_exempt": ["eso_*"],                       # owner's esoteric reservation (D10; halved 2026-10-09)
    "droppable": ["eso_modern", "eso_nc", "minds_modern", "minds_nc"],
    # per-work budgets: effective exposures per WORK at the budget point, split across distinct translations
    "work_budgets": {
        "eso_*": {"tier_label": "tier", "member_tier": {"eso_fav": "F", "eso_modern": "modern"},
                  "targets": {"S": {"2.5T": 6, "5T": 9, "10T": 12}, "F": {"2.5T": 6, "5T": 9, "10T": 12},
                              "A": {"2.5T": 1.5, "5T": 2, "10T": 3}, "B": {"2.5T": 1, "5T": 1, "10T": 1},
                              "modern": {"2.5T": 1, "5T": 1.5, "10T": 2}},
                  "work_cap_tokens": {"S": {"2.5T": 15e6, "5T": 22.5e6, "10T": 30e6},
                                      "A": {"2.5T": 7.5e6, "5T": 10e6, "10T": 15e6}}},
        "minds_*": {"tier_label": "tier", "member_tier": {},
                    "targets": {"S": {"2.5T": 4, "5T": 4, "10T": 4}, "A": {"2.5T": 2, "5T": 3, "10T": 4},
                                "B": {"2.5T": 1, "5T": 1, "10T": 1}},
                    "work_cap_tokens": {}},
    },
    "spacing": {"base_frac": 0.10, "margin": 0.10},       # construction margin over the floor (merge granularity)
}


def _match(pattern: str, name: str) -> bool:
    return name.startswith(pattern[:-1]) if pattern.endswith("*") else name == pattern


def lookup(table: dict[str, Any], name: str, default: Any = None) -> Any:
    best = None
    for pat, v in table.items():
        if _match(pat, name) and (best is None or len(pat) > len(best[0])):
            best = (pat, v)
    return best[1] if best else default


# --------------------------------------------------------------------------- per-document rates


@dataclass
class MemberPlan:
    name: str
    mb: MemberBlocks
    cfg: dict[str, Any]
    doc_first: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))   # sidecar entry index per doc (chunk 0 / piece 0)
    doc_gid: np.ndarray = field(default_factory=lambda: np.zeros(0, _U64))
    doc_tokens: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # all entries incl. EOS
    doc_rate: np.ndarray = field(default_factory=lambda: np.zeros(0))
    entry_doc: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))   # doc ordinal per sidecar entry
    cap: float = 4.0
    exempt: bool = False
    klass: Any = None
    labs: Any = None
    wb: Any = None
    work_x: Any = None
    budget_point: str = "10T"
    exempt_patterns: tuple = ()
    doc_exempt: Any = None
    doc_work: Any = None
    work_caps: Any = None
    doc_cap: Any = None
    index_sha256: str = ""
    _xc: Any = None                       # immutable expansion state (entry tokens, kdoc, is-last flags), built once


PARK_ATTRS = ("doc_gid", "doc_tokens", "doc_rate", "klass", "doc_cap", "doc_exempt", "work_x")


PARK_MIN = 4096


def _release(mp: MemberPlan, full: bool = False, scratch: pathlib.Path | None = None) -> None:
    """Drop a member's sidecars and per-entry state. With ``scratch``, its per-document arrays are parked in
    copy-on-write memory maps (file-backed: they leave the resident set until the member is processed again); with
    ``full``, they are dropped (the member is done)."""
    if mp.mb is not None:
        mp.index_sha256 = mp.mb.index_sha256
    mp.mb, mp.entry_doc, mp.doc_first, mp._xc = None, None, None, None
    if full:
        for a in PARK_ATTRS:
            setattr(mp, a, None)
        mp.labs = None
        return
    if scratch is not None:
        d = scratch / "park" / mp.name
        d.mkdir(parents=True, exist_ok=True)
        for a in PARK_ATTRS:
            v = getattr(mp, a)
            if isinstance(v, np.ndarray) and not isinstance(v, np.memmap) and v.size > PARK_MIN:
                np.save(d / f"{a}.npy", v)
                setattr(mp, a, np.load(d / f"{a}.npy", mmap_mode="c"))
        if mp.labs is not None and not isinstance(mp.labs.idx, np.memmap) and mp.labs.idx.size > PARK_MIN:
            np.save(d / "labs.npy", mp.labs.idx)
            mp.labs.idx = np.load(d / "labs.npy", mmap_mode="c")


def _reopen(mp: MemberPlan, corpus: str) -> None:
    if mp.mb is not None:
        return
    mp.mb = MemberBlocks.open(corpus, mp.name)
    if mp.mb.index_sha256 != mp.index_sha256:
        raise RuntimeError(f"{mp.name}: corpus index changed during assembly")
    mp.doc_first, g, _, mp.entry_doc = doc_view(mp.mb)
    if not np.array_equal(g, np.asarray(mp.doc_gid)):
        raise RuntimeError(f"{mp.name}: documents changed during assembly")
    for a in PARK_ATTRS:                              # the member being processed: its arrays back in memory
        v = getattr(mp, a)
        if isinstance(v, np.memmap):
            setattr(mp, a, np.array(v))


def _xstate(mp: MemberPlan) -> dict[str, np.ndarray]:
    if mp._xc is None:
        e = mp.mb.e
        g, c = e["e_gid"], e["e_chunk"].astype(np.int64)
        last = np.ones(g.size, bool)          # final entry of its document (a doc's entries are consecutive)
        if g.size > 1:
            last[:-1] = (g[1:] != g[:-1]) | (c[1:] == 0)
        mp._xc = {"eptr": mp.mb.entry_ptr.astype(np.int64),
                  "tok": e["e_len"].astype(np.int64) + e["e_eos"].astype(np.int64),
                  "kdoc": np.ceil(mp.doc_rate - 1e-12).astype(np.int64), "last": last}
    return mp._xc


def doc_view(mb: MemberBlocks) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Docs of a member (entries grouped by gid): first entry, gid, total tokens, entry -> doc ordinal."""
    g = mb.e["e_gid"]
    ent_tok = mb.e["e_len"].astype(np.int64) + mb.e["e_eos"].astype(np.int64)
    ug, first, inv = np.unique(g, return_index=True, return_inverse=True)
    tok = np.bincount(inv, weights=ent_tok, minlength=ug.size).astype(np.int64)
    return first.astype(np.int64), ug.astype(_U64), tok, inv.astype(np.int64)


class Labels:
    """Per-document labels without a per-document Python object: a label id per document + the member's label
    table; ``nonempty()`` lists the (few) labelled documents."""

    def __init__(self, tab: dict[str, Any], lab_idx: np.ndarray):
        self.tab = tab
        self.idx = np.asarray(lab_idx, dtype=np.int64)
        ids = [int(k) for k, v in tab.items() if v]
        self._ne = np.flatnonzero(np.isin(self.idx, np.asarray(ids, dtype=np.int64))) if ids else np.zeros(0, np.int64)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.tab.get(str(int(self.idx[i])), {})

    def __len__(self) -> int:
        return int(self.idx.size)

    def nonempty(self) -> np.ndarray:
        return self._ne

    def per_label(self, fn) -> np.ndarray:
        """fn(label dict) evaluated once per distinct label id, broadcast to documents."""
        u, inv = np.unique(self.idx, return_inverse=True)
        return np.asarray([fn(self.tab.get(str(int(x)), {})) for x in u])[inv] if u.size else np.zeros(0)


def labels_of(mb: MemberBlocks, first: np.ndarray) -> Labels:
    return Labels(mb.index.get("labels", {}), mb.e["e_label"][first])


def _where_ok(where: dict[str, Any], lab: dict[str, Any], klass: int) -> bool:
    for k, v in where.items():
        if k == "class":
            if klass not in (v if isinstance(v, list) else [v]):
                return False
        elif isinstance(v, list):
            if lab.get(k) not in v:
                return False
        elif lab.get(k) != v:
            return False
    return True


def member_prepare(mp: MemberPlan, rep: dict[str, Any], relaxed: bool) -> None:
    mb, cfg = mp.mb, mp.cfg
    mp.doc_first, mp.doc_gid, mp.doc_tokens, mp.entry_doc = doc_view(mb)
    caps = lookup(rep["caps"], mp.name, rep["default_cap"])
    mp.cap = float(cfg.get("cap", caps[1] if relaxed else caps[0]))
    mp.exempt = bool(cfg.get("cap_exempt", any(_match(p, mp.name) for p in rep.get("cap_exempt", []))))
    blk_of_first = np.searchsorted(mb.entry_ptr.astype(np.int64), mp.doc_first, side="right") - 1
    mp.klass = mb.klass[blk_of_first].astype(np.int64) if mb.klass.size else np.zeros(mp.doc_gid.size, np.int64)
    mp.labs = labels_of(mb, mp.doc_first)
    # per-document cap: a labelled document follows its labelling member's cap (a minds overlay whose canonical copy
    # lives in a base member keeps the minds cap)
    mp.doc_cap = np.full(mp.doc_gid.size, mp.cap)
    for i in mp.labs.nonempty().tolist():
        lab = mp.labs[i]
        lm = lab.get("member")
        if lm and lm != mp.name:
            lc = lookup(rep["caps"], str(lm), None)
            if lc is not None:
                mp.doc_cap[i] = float(lc[1] if relaxed else lc[0])
    mp.wb = cfg.get("work_budget") or (lookup(rep["work_budgets"], mp.name) if cfg.get("use_default_work_budget", True) else None)
    mp.work_x = None
    mp.exempt_patterns = tuple(rep.get("cap_exempt", []))


def _doc_wb(mp: MemberPlan, rep: dict[str, Any], lab: dict[str, Any]) -> Any:
    """The work-budget table that governs a document: by the member the document was labelled in (an eso/minds
    document stays budgeted when its canonical copy lives in a base member), else by the member itself."""
    owner = lab.get("member")
    if owner:
        wb = lookup(rep["work_budgets"], str(owner))
        if wb:
            return wb, str(owner)
    return mp.wb, mp.name


def global_work_budgets(mps: dict[str, MemberPlan], budget_point: str, rep: dict[str, Any],
                        disabled: list[tuple[str, list, np.ndarray]] | None = None) -> dict[str, Any]:
    """Per-WORK budgets across EVERY enabled member, for every document labelled by a work-budget member (also when
    its canonical copy lives in a base member).

    Exposure per document (per RUN): the member builder's frozen weight generator already split each work's tier
    target over its translations (max(1, E/n)), gave reprints 0 and overlays their base's 1x; T2 turned that into
    the canonical copy's ``exposure_<bp>`` (effective exposure when the overlay's base copy collapsed into the same
    cluster, else this member's epochs; 1 for documents the generator left unweighted). Those served numbers are
    used when present; a labelled document without them gets the tier target split over the work's canonical
    documents here, max(1, E / n) with n = its distinct translations (``translation_group``, else documents).
    Disabled lanes: a work that loses documents to a dropped lane has its remaining served documents scaled up by
    (all-lane total / enabled total), each at most max(1, E / n_enabled_translations) -- the generator's split for
    the translations that remain. Reconciliation (fails the plan): per work, no document above max(1, E) and the
    work's total at most max(n, E) (n = its served documents) -- a label table that no longer matches the canonical
    set cannot inflate a work -- and, after expansion, the realised served tokens within the per-work token cap."""
    works: dict[str, list] = {}
    key = "exposure_" + budget_point
    for name, mp in mps.items():
        mp.work_x = None
        mp.doc_work = {}
        for i in mp.labs.nonempty().tolist():        # labelled documents only: no tier target for an empty label
            lab = mp.labs[i]
            wb, owner = _doc_wb(mp, rep, lab)
            if not wb:
                continue
            t = lab.get(wb.get("tier_label", "tier")) or wb.get("member_tier", {}).get(owner) or "B"   # label tier first
            E = float(wb["targets"].get(t, {}).get(budget_point, 1.0))
            capt = wb.get("work_cap_tokens", {}).get(t, {}).get(budget_point)
            w = str(lab.get("work_id") or f"doc:{name}:{int(mp.doc_gid[i])}")
            x = lab.get(key)
            works.setdefault(w, []).append((name, i, E, capt, None if x is None else float(x)))
            mp.doc_work[i] = w
            if mp.work_x is None:
                mp.work_x = np.full(mp.doc_gid.size, np.nan)
    lost: dict[str, float] = {}                      # label exposure of each work held by disabled lanes
    for dname, dlabs, _ in disabled or []:
        dmp = MemberPlan(dname, None, {})
        for i in dlabs.nonempty().tolist():
            lab = dlabs[i]
            wb, _o = _doc_wb(dmp, rep, lab)
            if wb and lab.get("work_id") and lab.get(key) is not None:
                lost[str(lab["work_id"])] = lost.get(str(lab["work_id"]), 0.0) + float(lab[key])
    caps: dict[str, Any] = {}
    multi_member = from_labels = split_here = rescaled = capped = 0
    bad: list[str] = []
    for w, docs in works.items():
        E = max(d[2] for d in docs)
        cl = [d[3] for d in docs if d[3]]
        unl = [d for d in docs if d[4] is None]
        trs = {str(mps[n].labs[i].get("translation_group") or f"{n}:{i}") for n, i, _, _, _ in docs}
        e_split = max(1.0, E / max(1, len(trs)))
        tok = sum(float(mps[n].doc_tokens[i]) for n, i, _, _, _ in docs)
        for n, i, _, _, x in docs:
            mps[n].work_x[i] = x if x is not None else e_split
        if lost.get(w, 0.0) > 0:
            en = sum(mps[n].work_x[i] for n, i, _, _, _ in docs)
            pos_tr = {str(mps[n].labs[i].get("translation_group") or f"{n}:{i}") for n, i, _, _, _ in docs
                      if mps[n].work_x[i] > 0}
            if en > 0:
                f = (en + lost[w]) / en
                lim = max(1.0, E / max(1, len(pos_tr)))
                for n, i, _, _, _ in docs:
                    x = mps[n].work_x[i]
                    if x > 0:
                        mps[n].work_x[i] = max(x, min(x * f, lim))
                rescaled += 1
        from_labels += len(docs) - len(unl)
        split_here += len(unl)
        xs = [mps[n].work_x[i] for n, i, _, _, _ in docs]
        n_pos = sum(1 for v in xs if v > 0)
        # per document: <= max(1, E). Per work, only where the labels name translations (translation_group): the
        # translations' exposures (max over a translation's volumes) sum to <= max(n_translations, E). Without
        # translation labels volumes and translations are indistinguishable; the per-work token cap bounds the rest.
        tg_x: dict[str, float] = {}
        for (n, i, _, _, _), v in zip(docs, xs):
            g_ = mps[n].labs[i].get("translation_group")
            if g_ and v > 0:
                tg_x[str(g_)] = max(tg_x.get(str(g_), 0.0), v)
        if max(xs) > max(1.0, E) + 1e-6 or (tg_x and sum(tg_x.values()) > max(float(len(tg_x)), E) + 1e-6):
            bad.append(w)
        if cl:
            # the per-work cap bounds REPEATED tokens (served beyond each document's first traversal; CORPUS_MASTER
            # section 4): scale the repeats down when the allocation would exceed it
            capt = float(min(cl))
            rep_tok = sum(max(0.0, mps[n].work_x[i] - 1.0) * float(mps[n].doc_tokens[i]) for n, i, _, _, _ in docs)
            if rep_tok > capt:
                f = capt / rep_tok
                for n, i, _, _, _ in docs:
                    x = mps[n].work_x[i]
                    if x > 1.0:
                        mps[n].work_x[i] = 1.0 + (x - 1.0) * f
                capped += 1
            caps[w] = {"cap_tokens": capt, "tokens": tok,
                       "max_doc": max(float(mps[n].doc_tokens[i]) for n, i, _, _, _ in docs)}
        multi_member += len({d[0] for d in docs}) > 1
    for mp in mps.values():
        mp.work_caps = caps
    return {"works": len(works), "works_spanning_members": multi_member, "works_with_token_cap": len(caps),
            "docs_from_labels": from_labels, "docs_split_here": split_here, "rescaled_for_dropped_lanes": rescaled,
            "scaled_to_token_cap": capped,
            "inconsistent_works": len(bad),
            "inconsistent_examples": bad[:10]}


def member_rates(mp: MemberPlan) -> dict[str, Any]:
    cfg, gid, tok = mp.cfg, mp.doc_gid, mp.doc_tokens
    rate = np.ones(gid.size)
    info: dict[str, Any] = {"docs": int(gid.size), "tokens": int(tok.sum())}
    if mp.work_x is not None:
        has = ~np.isnan(mp.work_x)
        rate[has] = mp.work_x[has]
        works = set(mp.doc_work.values())
        info["work_budget"] = {"works": len(works), "docs": int(has.sum()),
                               "mean_exposure": float((rate[has] * tok[has]).sum() / max(1, tok[has].sum()))}
    # per-document exemption: a labelled document by its OWNER member (a minds document inside an eso member keeps
    # the minds cap), an unlabelled one by its containing member
    def _ex(lab):
        own = str(lab.get("member") or "")
        return any(_match(p, own) for p in mp.exempt_patterns) if own else bool(mp.exempt)
    mp.doc_exempt = mp.labs.per_label(_ex).astype(bool) if len(mp.labs) else np.full(gid.size, bool(mp.exempt))

    def where_mask(where: dict[str, Any]) -> np.ndarray:      # evaluated per distinct (label, class) pair
        if gid.size == 0:
            return np.zeros(0, bool)
        pair = np.stack([mp.labs.idx.astype(np.int64), mp.klass.astype(np.int64)], axis=1)
        u, inv = np.unique(pair, axis=0, return_inverse=True)
        ok = np.asarray([_where_ok(where, mp.labs.tab.get(str(int(li)), {}), int(kc)) for li, kc in u])
        return ok[np.asarray(inv).reshape(-1)].astype(bool)
    budgeted = (~np.isnan(mp.work_x)) if mp.work_x is not None else np.zeros(gid.size, bool)
    for s in cfg.get("strata", []):          # strata never override a reconciled per-work budget (drops still do)
        m = where_mask(s.get("where", {}))
        if float(s["rate"]) > 0:
            m &= ~budgeted                    # a positive override never replaces a reconciled budget; 0 still drops
        rate[m] = float(s["rate"])
        info.setdefault("strata", {})[s.get("name", "?")] = {"docs": int(m.sum()), "rate": float(s["rate"])}
    for s in cfg.get("drop_where", []):
        m = where_mask(s)
        rate[m] = 0.0
    mp.doc_rate = rate
    info["epoch_tokens"] = float((rate * tok).sum())
    return info


# --------------------------------------------------------------------------- member stream construction

LITERAL_SEAM_MAX_K = 4      # the literal 10% epoch seam is satisfiable for k-pass strata up to k = 4 (see seam_check)
ENTRY_DT = np.dtype([("block", "<u4"), ("nblk", "<u4"), ("epoch", "<u4"), ("k", "<u4"), ("pass", "<u4"),
                     ("rot", "<u4"), ("tokens", "<u8")])


def _frac_sel(gid: np.ndarray, seed: int, member: str, epoch: int) -> np.ndarray:
    return fmix64(gid ^ _U64(H(seed, "frac", member, epoch))).astype(np.float64) / 2.0 ** 64


def _pass_rot(gid: np.ndarray, seed: int, member: str, epoch: int) -> np.ndarray:
    return fmix64(np.asarray(gid, dtype=_U64) ^ _U64(H(seed, "passrot", member, epoch)))


def in_pass(rate: np.ndarray, j: Any, sel: np.ndarray, rot: np.ndarray | None = None) -> np.ndarray:
    """Does a doc with per-epoch rate ``rate`` take pass j of its stratum's k = ceil(rate) passes?

    It takes exactly floor(rate) passes, plus one more with probability frac(rate) (``sel`` = its draw for this
    epoch); WHICH passes is a per-(document, epoch) rotation ``rot`` mod k, so every pass of a fractional stratum
    holds about rate/k of its documents (equal lengths, like integer strata) instead of a short last pass."""
    fl = np.floor(rate)
    k = np.maximum(np.ceil(rate - 1e-12), 1.0)
    t = np.asarray(j, dtype=np.float64)
    if rot is not None:
        t = np.mod(t - (rot % k.astype(np.uint64)).astype(np.float64), k)
    return (t < fl) | ((t == fl) & (sel < rate - fl))


def _positions(w: np.ndarray) -> np.ndarray:
    """Token-weighted mid positions in [0, 1) of an ordered pass."""
    c = np.cumsum(w) - w / 2.0
    return c / max(float(w.sum()), 1e-12)


def _needs(prev_abs: np.ndarray, prev_u: np.ndarray, prev_pass: np.ndarray, gids: np.ndarray, pass_start: float,
           pass_len: float, cur_pass: int, floor_tok: float, literal_seam: bool, prev_end: np.ndarray | None = None,
           half_w: np.ndarray | None = None, lit_margin: float = 0.0) -> np.ndarray:
    """Lowest legal position (fraction of the new pass) of each group.

    Positions run on the stratum's own token clock (strata are merged token-proportionally, so it maps linearly onto
    the member stream). A group last seen at absolute position prev_abs must reappear at >= prev_abs + floor_tok,
    floor_tok = floor x the stratum's epoch tokens (10% for k = 1, 1/(2k) for k >= 2). For k = 1 the plan's literal
    seam rule holds on top: nothing from the last 10% of epoch e in the first 10% of e+1.
    """
    seen = prev_pass[gids] >= 0
    need = np.where(seen, (prev_abs[gids] + floor_tok - pass_start) / max(pass_len, 1e-12), -1.0)
    if literal_seam:
        # on group EXTENTS (a document may start anywhere inside its rotated group): a group whose previous extent
        # reached into the last 10% must START at or after 10% (+ a small margin for the strata merge)
        pe = prev_u[gids] if prev_end is None else prev_end[gids]
        hw = np.zeros(gids.size) if half_w is None else half_w
        need = np.where(seen & (cur_pass - prev_pass[gids] == 1) & (pe >= 0.9 - lit_margin),
                        np.maximum(need, 0.1 + lit_margin + hw), need)
    return need


def _seam_fix(order: np.ndarray, w: np.ndarray, need_of: dict, margin: float, rounds: int = 6) -> tuple[np.ndarray, int, int]:
    """Repair a pass so every group sits at or after its required position. Violators are taken in order of the
    position they need (latest first); each swaps with the earliest still-unused UNCONSTRAINED group placed at or
    after that position (a disjoint-set "next free" pointer over the donors sorted by position), so the donor can
    take any early slot. O(n log n + V) per round; positions are re-measured (token weights) between rounds.
    Returns (order, swaps, violations left). (``margin`` is already inside the requirement.)"""
    order = order.copy()
    w = w.astype(np.float64).copy()
    need = need_of["need"].copy()
    swaps = 0
    for _ in range(rounds):
        pos = _positions(w)
        bad = np.flatnonzero(pos < need)
        if bad.size == 0:
            return order, swaps, 0
        donors = np.flatnonzero(need <= 0.0)
        donors = donors[np.argsort(pos[donors], kind="stable")]
        dpos = pos[donors]
        nxt = np.arange(donors.size + 1)

        def find(i: int) -> int:
            root = i
            while nxt[root] != root:
                root = nxt[root]
            while nxt[i] != root:
                nxt[i], i = root, nxt[i]
            return root
        moved = 0
        for a in bad[np.argsort(-need[bad], kind="stable")]:
            j = find(int(np.searchsorted(dpos, need[a], side="left")))
            if j >= donors.size:
                continue
            b = donors[j]
            nxt[j] = j + 1
            order[[a, b]] = order[[b, a]]
            w[[a, b]] = w[[b, a]]
            need[[a, b]] = need[[b, a]]
            moved += 1
        swaps += moved
        if moved == 0:
            break
    left = int((_positions(w) < need).sum())
    return order, swaps, left


def build_member_stream(mp: MemberPlan, seed: int, epochs: float, spacing: dict[str, Any]) -> tuple[np.ndarray, dict]:
    """Epoch e, stratum k: k passes, each its own permutation pi(H(seed, m, e, k, j)); every pass is repaired
    against the group's previous appearance (previous pass, or the last pass of the previous epoch)."""
    mb = mp.mb
    groups = mb.groups()
    n_groups = int(groups.max()) + 1 if groups.size else 0
    g_first = np.searchsorted(groups, np.arange(n_groups))
    g_nblk = np.bincount(groups, minlength=n_groups)
    # per-entry state in the narrowest exact dtypes (the largest member has ~2e9 entries)
    ent_group = np.repeat(groups.astype(np.int32), np.diff(mb.entry_ptr).astype(np.int64))
    ent_tok = (mb.e["e_len"].astype(np.int32) + mb.e["e_eos"].astype(np.int32))
    rate = mp.doc_rate
    kdoc = np.ceil(rate - 1e-12).astype(np.int64)
    ent_k = kdoc.astype(np.int16)[mp.entry_doc]
    base, margin = float(spacing.get("base_frac", 0.10)), float(spacing.get("margin", 0.10))
    # whole epochs + one (covers the fractional epoch and realised-vs-expected drift of fractional rates);
    # exactly one epoch for a work-budget member (epochs == 1.0 means one pass of its budget)
    n_ep = 1 if epochs == 1.0 and mp.cfg.get("_auto") else int(math.floor(epochs + 1e-9)) + 1
    streams_all: list[np.ndarray] = []
    prev_u: dict[int, np.ndarray] = {}
    prev_end: dict[int, np.ndarray] = {}
    prev_abs: dict[int, np.ndarray] = {}
    prev_pass: dict[int, np.ndarray] = {}
    pass_no: dict[int, int] = {}
    clock: dict[int, float] = {}
    stats = {"seam_swaps": 0, "seam_violations_left": 0, "strata": {}}
    last_end_vt = np.full(n_groups, -1.0)          # per group: latest extent end in the previous epoch (fraction)
    ks = sorted(set(int(x) for x in np.unique(kdoc) if x > 0))
    for e in range(n_ep):
        per_k = []
        sel_doc = _frac_sel(mp.doc_gid, seed, mp.name, e)
        rot_doc = _pass_rot(mp.doc_gid, seed, mp.name, e)
        for k in ks:
            ents = np.flatnonzero(ent_k == k)
            if ents.size == 0:
                continue
            if k not in prev_u:
                prev_u[k] = np.zeros(n_groups)
                prev_end[k] = np.zeros(n_groups)
                prev_abs[k] = np.zeros(n_groups)
                prev_pass[k] = np.full(n_groups, -1, np.int64)
                pass_no[k] = 0
                clock[k] = 0.0
            tgs = []
            for j in range(k):
                takes = in_pass(rate[mp.entry_doc[ents]], j, sel_doc[mp.entry_doc[ents]], rot_doc[mp.entry_doc[ents]])
                tgs.append(np.bincount(ent_group[ents][takes], weights=ent_tok[ents][takes], minlength=n_groups))
            stratum_epoch = float(sum(t.sum() for t in tgs))
            floor_tok = (base if k == 1 else 1.0 / (2 * k)) * stratum_epoch
            rows = []

            def mk_rows(order_, tgv, jj):
                r = np.zeros(order_.size, ENTRY_DT)
                r["block"] = g_first[order_]
                r["nblk"] = g_nblk[order_]
                r["epoch"] = e
                r["k"] = k
                r["pass"] = jj
                # in-block document rotation is per (epoch, group): the k passes of an epoch keep a block's document
                # order, so a document's traversals in consecutive passes are exactly one pass apart within a group
                r["rot"] = (fmix64(order_.astype(_U64) ^ _U64(H(seed, "rot", mp.name, e))) & _U64(0xFFFFFFFF)).astype(np.uint32)
                r["tokens"] = tgv[order_].astype(np.uint64)
                return r
            for j, tg in enumerate(tgs):
                ug = np.flatnonzero(tg > 0)
                if ug.size == 0:
                    pass_no[k] += 1
                    continue
                order = ug[perm(ug.size, seed, mp.name, e, k, j)]
                plen = float(tg[order].sum())
                if spacing.get("seam_fix", True):
                    need = _needs(prev_abs[k], prev_u[k], prev_pass[k], order, clock[k], plen, pass_no[k],
                                  floor_tok * (1.0 + margin), literal_seam=False)
                    if j == 0 and e > 0 and k <= LITERAL_SEAM_MAX_K:
                        # the literal epoch seam, ACROSS strata: a group whose extent reached the last 10% of epoch e
                        # in ANY stratum (a block can hold documents of several rates; the epoch's virtual-time
                        # clock) starts at or after 10% of epoch e+1. Applies to strata with k <= 4: the groups in
                        # the last 10% of an epoch are the last 0.1k of its final pass and must fit into the last
                        # 1 - 0.1k of the next first pass, which is impossible once 0.1k > 1/2 (k >= 5); those
                        # strata are governed by their 1/(2k) floor
                        lm = base * margin
                        hw = tg[order] / (2.0 * max(plen, 1e-12))
                        need = np.where(last_end_vt[order] >= 1.0 - base - lm,
                                        np.maximum(need, min(0.999, (base + lm) * k) + hw), need)
                    order0, need0 = order, need
                    order, sw, left = _seam_fix(order, tg[order], {"need": need}, margin)
                    if left:
                        # a stratum of few, large groups (whole books) cannot be re-permuted legally: fall back to
                        # the previous traversal order (each group ~one pass after its previous traversal, never
                        # closer than the floor); keep whichever arrangement leaves fewer violations
                        key_ = np.where(prev_pass[k][order0] >= 0, prev_abs[k][order0], -1e300)   # earliest-seen first
                        alt = order0[np.argsort(key_, kind="stable")]
                        need_alt = need0[np.argsort(key_, kind="stable")]
                        left_alt = int((_positions(tg[alt]) < need_alt).sum())
                        if left_alt < left:
                            order, left = alt, left_alt
                            stats["order_fallbacks"] = stats.get("order_fallbacks", 0) + 1
                    stats["seam_swaps"] += sw
                    stats["seam_violations_left"] += left
                u = _positions(tg[order])
                prev_u[k][order] = u
                prev_end[k][order] = np.cumsum(tg[order]) / max(plen, 1e-12)
                prev_abs[k][order] = clock[k] + u * plen
                prev_pass[k][order] = pass_no[k]
                pass_no[k] += 1
                clock[k] += plen
                rows.append(mk_rows(order, tg, j))
            if not rows:
                continue
            R = np.concatenate(rows)                    # passes back to back, each its own permutation
            per_k.append(R)
            st = stats["strata"].setdefault(str(k), {"docs": int((kdoc == k).sum()), "entries": 0})
            st["entries"] += int(R.size)
        # merge strata streams by token-proportional virtual time
        if per_k:
            vt, src = [], []
            for si, R in enumerate(per_k):
                c = np.cumsum(R["tokens"].astype(np.float64))
                vt.append(c / max(c[-1], 1.0))
                src.append(np.full(R.size, si))
            vt = np.concatenate(vt)
            src = np.concatenate(src)
            allr = np.concatenate(per_k)
            last_end_vt = np.full(n_groups, -1.0)
            np.maximum.at(last_end_vt, groups[allr["block"].astype(np.int64)], vt)    # vt = end fraction of each row
            streams_all.append(allr[np.lexsort((src, vt))])
    stream = np.concatenate(streams_all) if streams_all else np.zeros(0, ENTRY_DT)
    return stream, stats


# --------------------------------------------------------------------------- expansion (shared with the reader)


def expand(mp: MemberPlan, entries: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Doc-entry stream of an entry array: sidecar entry index, gid, chunk, tokens (incl. EOS), entry ordinal.

    Inside each block the documents taking the entry's pass are emitted in rotated order (rot + block) mod n.
    """
    mb = mp.mb
    xc = _xstate(mp)
    eptr = xc["eptr"]
    ent_tok, kdoc = xc["tok"], xc["kdoc"]
    rate = mp.doc_rate
    out_idx, out_ord = [], []
    # expand entries to blocks
    nb = entries["nblk"].astype(np.int64)
    eo = np.repeat(np.arange(entries.size), nb)
    blk = np.repeat(entries["block"].astype(np.int64), nb) + (np.arange(eo.size) - np.repeat(np.cumsum(nb) - nb, nb))
    # per block: its sidecar entries, filtered by stratum/pass, rotated
    lo, hi = eptr[blk], eptr[blk + 1]
    cnt = hi - lo
    ent = np.repeat(lo, cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    owner = np.repeat(np.arange(blk.size), cnt)               # block-instance ordinal
    E = entries[eo[owner]]
    d = mp.entry_doc[ent]
    sel = np.empty(ent.size)
    rot = np.empty(ent.size, dtype=_U64)
    for ep in np.unique(E["epoch"]):            # fractional draws only for the documents of this batch
        m = E["epoch"] == ep
        sel[m] = _frac_sel(mp.doc_gid[d[m]], seed, mp.name, int(ep))
        rot[m] = _pass_rot(mp.doc_gid[d[m]], seed, mp.name, int(ep))
    keep = (kdoc[d] == E["k"].astype(np.int64)) & in_pass(rate[d], E["pass"].astype(np.int64), sel, rot)
    # rotation inside the block instance, by DOCUMENT units (a passage-cut document's pieces stay together and in
    # order): unit u = ordinal of the entry's document among the block's documents in slot order
    slot = ent - np.repeat(lo, cnt)
    g = mb.e["e_gid"][ent]
    newu = np.ones(ent.size, bool)
    newu[1:] = (owner[1:] != owner[:-1]) | (g[1:] != g[:-1])
    cu = np.cumsum(newu)
    bstart = np.concatenate([[0], np.cumsum(cnt)])[:-1]
    u = cu - np.repeat(cu[bstart] if ent.size else np.zeros(0, np.int64), cnt)
    nunits = np.repeat(np.add.reduceat(newu, bstart) if ent.size else np.zeros(0, np.int64), cnt)
    rot = (E["rot"].astype(np.int64) + blk[owner]) % np.maximum(nunits, 1)
    ru = (u - rot) % np.maximum(nunits, 1)
    order = np.lexsort((slot, ru, owner))
    ent, owner, keep = ent[order], owner[order], keep[order]
    ent, owner = ent[keep], owner[keep]
    out_idx.append(ent)
    out_ord.append(eo[owner])
    ent = np.concatenate(out_idx)
    return {"entry": ent, "gid": mb.e["e_gid"][ent], "chunk": mb.e["e_chunk"][ent], "tokens": ent_tok[ent],
            "last": xc["last"][ent], "order_entry": np.concatenate(out_ord)}


def expand_batched(mp: MemberPlan, entries: np.ndarray, seed: int, batch: int = 1 << 18) -> dict[str, np.ndarray]:
    """``expand`` over bounded batches of stream entries, keeping only compact columns (the per-batch temporaries of
    the expansion never cover the whole member stream)."""
    cols: dict[str, list] = {k: [] for k in ("entry", "gid", "chunk", "tokens", "last", "order_entry")}
    dt = {"entry": np.int64, "gid": np.uint64, "chunk": np.uint32, "tokens": np.uint32, "last": bool,
          "order_entry": np.int64}
    for a in range(0, max(entries.size, 1), batch):
        x = expand(mp, entries[a:a + batch], seed)
        x["order_entry"] = x["order_entry"] + a
        for k in cols:
            cols[k].append(np.asarray(x[k], dtype=dt[k]))
        del x
    return {k: (np.concatenate(v) if v else np.zeros(0, dt[k])) for k, v in cols.items()}


# --------------------------------------------------------------------------- checks


def spacing_report(x: dict[str, np.ndarray], kdoc_of_entry: np.ndarray, epoch_tokens: float, base: float,
                   stratum_share: dict[int, float] | None = None) -> dict[str, Any]:
    pos = np.concatenate([[0], np.cumsum(x["tokens"], dtype=np.int64)])[:-1]
    start = x["chunk"] == 0
    g, p, k = x["gid"][start], pos[start], kdoc_of_entry[start]
    o = np.lexsort((p, g))
    g, p, k = g[o], p[o], k[o]
    same = g[1:] == g[:-1]
    gaps = (p[1:] - p[:-1])[same]
    gk = k[1:][same]
    out = {"traversals": int(start.sum()), "repeat_pairs": int(gaps.size), "by_k": {}, "ok": True}
    tot = float(x["tokens"].sum())
    for kk in np.unique(gk):
        # k = 1: 10% of the member epoch. k >= 2: 1/(2k) of the STRATUM's epoch (its share of the member epoch):
        # a stratum is laid out as k passes 1/k of ITS epoch apart (PLAN 6.2 item 3); strata merge by virtual time
        # at block-group granularity, so a small stratum's gaps in member tokens track its own passes
        if kk == 1:
            floor = base * epoch_tokens
        else:
            share = (stratum_share or {}).get(int(kk))
            if share is None:
                share = float(x["tokens"][kdoc_of_entry == kk].sum()) / max(tot, 1.0)
            floor = share * epoch_tokens / (2.0 * kk)
        gg = gaps[gk == kk]
        r = {"pairs": int(gg.size), "min": int(gg.min()), "p1": float(np.percentile(gg, 1)), "floor": float(floor),
             "min_over_floor": float(gg.min() / floor) if floor else None}
        r["ok"] = bool(gg.min() >= floor)
        out["ok"] &= r["ok"]
        out["by_k"][str(int(kk))] = r
    return out


def seam_check(x: dict[str, np.ndarray], entries: np.ndarray, kdoc_of_entry: np.ndarray, epoch_tokens: float,
               frac: float = 0.10) -> dict[str, Any]:
    """The literal seam rule on the REALISED order, independent of how it was built, at BLOCK-GROUP level (a group =
    one stream entry: a block, or a long document's continuation blocks): a group whose realised extent (in any stratum) reaches
    into the last ``frac`` of epoch e must not start an appearance within the first ``frac`` of epoch e+1, for every
    stratum with k <= 4 (beyond, the last 0.1k of a final pass cannot fit into the last 1 - 0.1k of the next first
    pass; those strata are governed by their 1/(2k) floor, checked by spacing_report). Epoch boundaries come
    from ALL realised entries (every stratum); epoch lengths are the realised ones (the last epoch, possibly cut,
    uses ``epoch_tokens``)."""
    if x["gid"].size == 0:
        return {"checked": 0, "violations": 0}
    t = x["tokens"].astype(np.float64)
    start_all = np.concatenate([[0.0], np.cumsum(t)])[:-1]
    end_all = start_all + t
    oe = x["order_entry"].astype(np.int64)
    ep_all = entries["epoch"][oe].astype(np.int64)
    n_ep = int(ep_all.max()) + 1
    est = np.full(n_ep + 1, np.inf)
    np.minimum.at(est, ep_all, start_all)
    est[n_ep] = end_all[-1]
    for e in range(n_ep - 1, -1, -1):                       # an epoch with no entries starts where the next does
        if not np.isfinite(est[e]):
            est[e] = est[e + 1]
    length = np.diff(est)
    length[-1] = max(length[-1], epoch_tokens)
    # realised extent of every group instance (its rows are contiguous in the expanded stream)
    newg = np.ones(oe.size, bool)
    newg[1:] = oe[1:] != oe[:-1]
    gs = np.flatnonzero(newg)
    g_entry = oe[gs]
    g_start = start_all[gs]
    g_end = np.maximum.reduceat(end_all, gs)
    # the constrained appearance is a k = 1 one; its previous appearance may come from ANY stratum (a block can hold
    # documents of several rates)
    g_k = entries["k"][g_entry].astype(np.int64)
    kmax_lit = LITERAL_SEAM_MAX_K                                # k <= 4: the literal rule is satisfiable
    grp = entries["block"][g_entry].astype(np.int64)        # a group is identified by its first block
    ep = entries["epoch"][g_entry].astype(np.int64)
    # per (group, epoch): the latest realised end in ANY stratum, and the earliest start among k <= 4 appearances;
    # a boundary e -> e+1 is broken when that end lies in the last 10% of e and that start in the first 10% of e+1
    # (no reliance on which appearance happens to be consecutive)
    key = grp * np.int64(n_ep + 1) + ep
    uk, inv = np.unique(key, return_inverse=True)
    mx_end = np.full(uk.size, -np.inf)
    np.maximum.at(mx_end, inv, g_end)
    mn_start = np.full(uk.size, np.inf)
    lit = g_k <= kmax_lit
    np.minimum.at(mn_start, inv[lit], g_start[lit])
    ug, ue = uk // np.int64(n_ep + 1), uk % np.int64(n_ep + 1)
    nxt = np.searchsorted(uk, uk + 1)                          # the same group's next epoch, if present
    has = (nxt < uk.size) & (uk[np.minimum(nxt, uk.size - 1)] == uk + 1)
    i0 = np.flatnonzero(has)
    i1 = nxt[i0]
    same = np.zeros(0, bool) if i0.size == 0 else np.isfinite(mn_start[i1])
    prev_end_rel = (mx_end[i0] - est[ue[i0]]) / length[ue[i0]]
    next_start_rel = (mn_start[i1] - est[ue[i1]]) / length[ue[i1]]
    bad = same & (prev_end_rel > 1.0 - frac + 1e-12) & (next_start_rel < frac - 1e-12)
    return {"checked": int(same.sum()), "violations": int(bad.sum())}


def exposure_counts(x: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    start = x["chunk"] == 0
    return np.unique(x["gid"][start], return_counts=True)


# --------------------------------------------------------------------------- staged (disk-backed) expansion

STAGE_COLS = {"entry": np.int64, "chunk": np.uint32, "tokens": np.uint32, "last": np.uint8, "order_entry": np.int64}


class Staged:
    """One member's expanded order (one row per document chunk / piece traversal) staged to disk as column files and
    read back in bounded chunks: assembly memory never holds the whole expanded stream."""

    def __init__(self, d: pathlib.Path):
        self.d = d
        self.n = 0

    def write(self, mp: MemberPlan, entries: np.ndarray, seed: int, rows: int = 1 << 21) -> "Staged":
        """Expansion in batches of about ``rows`` traversal rows (a stream entry expands to its blocks' entries)."""
        self.d.mkdir(parents=True, exist_ok=True)
        per_blk = max(1.0, mp.mb.e["e_gid"].size / max(1, mp.mb.n_blocks))
        nrow = entries["nblk"].astype(np.float64) * per_blk
        cs = np.cumsum(nrow)                           # entry boundaries every ~rows rows
        cut_at = np.unique(np.searchsorted(cs, np.arange(rows, cs[-1] + rows, rows), side="left") + 1) if cs.size else []
        bounds = sorted({0, int(entries.size)} | {int(min(c, entries.size)) for c in np.asarray(cut_at).tolist()})
        fhs = {k: open(self.d / f"{k}.bin", "wb") for k in STAGE_COLS}
        try:
            for a, b in zip(bounds[:-1], bounds[1:]):
                batch = b - a
                x = expand(mp, entries[a:a + batch], seed)
                x["order_entry"] = x["order_entry"] + a
                for k, dt in STAGE_COLS.items():
                    np.asarray(x[k], dtype=dt).tofile(fhs[k])
                self.n += int(x["entry"].size)
                del x
        finally:
            for fh in fhs.values():
                fh.close()
        return self

    ROWS = 1 << 21

    def chunks(self, end: int | None = None, rows: int | None = None):
        rows = rows or self.ROWS
        end = self.n if end is None else min(end, self.n)
        mm = {k: (np.memmap(self.d / f"{k}.bin", dtype=dt, mode="r") if self.n else np.zeros(0, dt))
              for k, dt in STAGE_COLS.items()}
        for a in range(0, end, rows):
            b = min(end, a + rows)
            yield a, b, {k: np.asarray(v[a:b]) for k, v in mm.items()}
        del mm

    def remove(self) -> None:
        import shutil
        shutil.rmtree(self.d, ignore_errors=True)


def find_cuts(mp: MemberPlan, st: Staged, quotas: list[int], s3: list[bool] | None = None,
              s3_allowed: float | None = None) -> dict[str, Any]:
    """Stage cuts on the staged order, streamed: stage s ends at the minimal prefix reaching its cumulative quota at
    which NO traversal is open (every document started before the cut has emitted its final chunk; rotation can
    interleave a continuation document's chunks with other documents). The hard per-document cap: when a traversal
    start before the final cut would exceed its document's cap (stage-share rounding, fractional draws), the member
    ends at the last traversal-complete prefix before that start (``clamp_tokens`` reported). With ``s3_allowed``,
    the stages flagged in ``s3`` together never serve more tokens than that (PLAN section 5 rule 2): a cut that would
    pass the bound moves back to the last traversal-complete prefix within it (``s3_shortfall`` reported)."""
    targets, t = [], 0
    for q in quotas:
        t += q
        targets.append((t, q > 0))
    cuts: list[int] = []
    cum_at: dict[int, int] = {0: 0}
    occ = np.zeros(mp.doc_gid.size, np.int32)
    capf = np.floor(np.asarray(mp.doc_cap, dtype=np.float64) + 1e-9)
    exempt = np.asarray(mp.doc_exempt, dtype=bool) if mp.doc_exempt is not None else np.zeros(mp.doc_gid.size, bool)
    cum0, open0, last_closed, last_closed_cum = 0, 0, 0, 0
    first_over = None                                   # (row, last closed prefix before it, its cum)
    ti, at, seeking = 0, 0, None                        # seeking = row index whose prefix must be closed
    total = 0
    s3 = s3 or [False] * len(quotas)
    s3_base = None                                      # cumulative tokens at the start of the first S3 stage
    best_le = None                                      # last closed prefix (L, cum) within the S3 bound
    s3_short = 0
    for a, b, c in st.chunks():
        tok = c["tokens"].astype(np.int64)
        cumc = cum0 + np.cumsum(tok)
        startm = c["chunk"] == 0
        openc = open0 + np.cumsum(startm.astype(np.int64)) - np.cumsum(c["last"].astype(np.int64))
        closed = np.flatnonzero(openc == 0)             # prefix length a + j + 1 is closed
        # cap: occurrence index of each traversal start (earlier chunks + earlier in this chunk)
        sidx = np.flatnonzero(startm)
        if sidx.size and first_over is None:
            d = mp.entry_doc[c["entry"][sidx]]
            o = np.argsort(d, kind="stable")
            ds = d[o]
            newg = np.ones(ds.size, bool)
            newg[1:] = ds[1:] != ds[:-1]
            rank = np.arange(ds.size) - np.maximum.accumulate(np.where(newg, np.arange(ds.size), 0))
            occ_s = np.empty(ds.size, np.int64)
            occ_s[o] = occ[ds] + rank
            ov = np.flatnonzero((occ_s >= capf[d]) & ~exempt[d])
            if ov.size:
                j = int(sidx[ov[0]])
                k_ = int(np.searchsorted(closed, j - 1, side="right")) - 1     # closed prefixes of length <= j
                if k_ >= 0 and a + closed[k_] + 1 > last_closed:
                    lc, lcc = a + int(closed[k_]) + 1, int(cumc[closed[k_]])
                else:
                    lc, lcc = last_closed, last_closed_cum
                first_over = (a + j, lc, lcc)
            np.add.at(occ, d, 1)
        while ti < len(targets):
            tgt, pos_q = targets[ti]
            if s3[ti] and s3_base is None:
                s3_base = cum_at[at]
            hi = s3_base + s3_allowed if (s3[ti] and s3_allowed is not None) else None
            if hi is not None and closed.size:          # closed prefixes of this chunk within the bound
                okc = closed[(cumc[closed] <= hi) & (a + closed + 1 >= at)]
                if okc.size:
                    best_le = (a + int(okc[-1]) + 1, int(cumc[okc[-1]]))
            if not pos_q:
                cuts.append(at)
                ti += 1
                continue
            if seeking is None:
                j = int(np.searchsorted(cumc, tgt, side="left"))
                if j >= cumc.size:
                    break
                seeking = max(at, a + j + 1)
            k_ = int(np.searchsorted(closed, seeking - a - 1, side="left"))
            if k_ >= closed.size:
                break
            nat, ncum = a + int(closed[k_]) + 1, int(cumc[closed[k_]])
            if hi is not None and ncum > hi:            # the S3 bound: back to the last closed prefix within it
                if best_le is not None and best_le[0] >= at:
                    nat, ncum = best_le
                else:
                    nat, ncum = at, cum_at[at]
                s3_short += int(tgt - ncum) if tgt > ncum else 0
            at = nat
            cum_at[at] = ncum
            cuts.append(at)
            ti += 1
            seeking = None
        if closed.size:
            last_closed = a + int(closed[-1]) + 1
            last_closed_cum = int(cumc[closed[-1]])
        cum0, open0 = int(cumc[-1]) if cumc.size else cum0, int(openc[-1]) if openc.size else open0
        total = cum0
        if ti >= len(targets):
            break
    out = {"ok": ti >= len(targets), "stream_tokens": total, "cuts": cuts, "clamp_tokens": 0, "s3_shortfall": s3_short}
    if not out["ok"]:
        return out
    end = cuts[-1] if cuts else 0
    if first_over is not None and first_over[0] < end:
        new_end, new_cum = first_over[1], first_over[2]
        out["clamp_tokens"] = int(cum_at[end] - new_cum)
        out["cuts"] = [min(cc, new_end) for cc in cuts]
        cum_at[new_end] = new_cum
    out["cum_at"] = {int(k): int(v) for k, v in cum_at.items() if k in set(out["cuts"]) | {0}}
    return out


class SpacingAcc:
    """Streaming ``spacing_report``: per document the previous traversal start; per stratum k the gap count, the
    exact minimum and a 1/16-octave histogram (p1)."""

    def __init__(self, n_docs: int):
        self.last = np.full(n_docs, -1, np.int64)
        self.k: dict[int, dict] = {}
        self.starts = 0

    def update(self, d: np.ndarray, p: np.ndarray, k: np.ndarray) -> None:
        self.starts += int(d.size)
        if d.size == 0:
            return
        o = np.lexsort((p, d))
        d, p, k = d[o], p[o], k[o]
        newg = np.ones(d.size, bool)
        newg[1:] = d[1:] != d[:-1]
        prev = np.empty(d.size, np.int64)
        prev[1:] = p[:-1]
        prev[newg] = self.last[d[newg]]
        lastg = np.ones(d.size, bool)
        lastg[:-1] = newg[1:]
        self.last[d[lastg]] = p[lastg]
        has = prev >= 0
        gaps, gk = (p - prev)[has], k[has]
        for kk in np.unique(gk).tolist():
            gg = gaps[gk == kk]
            r = self.k.setdefault(int(kk), {"pairs": 0, "min": None, "hist": np.zeros(1100, np.int64)})
            r["pairs"] += int(gg.size)
            r["min"] = int(gg.min()) if r["min"] is None else min(r["min"], int(gg.min()))
            bins = np.minimum((np.log2(gg.astype(np.float64) + 1.0) * 16).astype(np.int64), 1099)
            np.add.at(r["hist"], bins, 1)

    def result(self, epoch_tokens: float, base: float, shares: dict[int, float]) -> dict[str, Any]:
        out = {"traversals": self.starts, "repeat_pairs": int(sum(r["pairs"] for r in self.k.values())), "by_k": {},
               "ok": True}
        for kk in sorted(self.k):
            r = self.k[kk]
            # k = 1: 10% of the member epoch. k >= 2: 1/(2k) of the STRATUM's epoch (its share of the member epoch,
            # from the plan): a stratum is laid out as k passes 1/k of ITS epoch apart (PLAN 6.2 item 3)
            floor = base * epoch_tokens if kk == 1 else shares.get(kk, 1.0) * epoch_tokens / (2.0 * kk)
            cs = np.cumsum(r["hist"])
            b1 = int(np.searchsorted(cs, max(1, int(np.ceil(0.01 * r["pairs"])))))
            res = {"pairs": r["pairs"], "min": r["min"], "p1": float(2 ** (b1 / 16) - 1), "floor": float(floor),
                   "min_over_floor": float(r["min"] / floor) if floor else None}
            res["ok"] = bool(r["min"] >= floor)
            out["ok"] &= res["ok"]
            out["by_k"][str(kk)] = res
        return out


class SeamAcc:
    """Streaming ``seam_check`` (same rule): per (group, epoch) the latest realised end in any stratum and the
    earliest start of a k <= LITERAL_SEAM_MAX_K appearance; epochs arrive in order, a boundary e -> e+1 is judged
    once both epochs' lengths are known (the last epoch: max(realised, epoch_tokens))."""

    def __init__(self, n_groups: int, frac: float):
        self.n, self.frac = n_groups, frac
        self.ep: dict[int, dict] = {}                # epoch -> {"est", "mx", "mn"}
        self.order: list[int] = []
        self.checked = self.violations = 0

    def _arr(self, e: int, est: float) -> dict:
        if e not in self.ep:
            self.ep[e] = {"est": est, "mx": np.full(self.n, -np.inf), "mn": np.full(self.n, np.inf)}
            self.order.append(e)
            if len(self.order) >= 3:                 # epoch order[-3] -> order[-2] length now known
                self._judge(self.order[-3], self.order[-2], self.ep[self.order[-1]]["est"] - self.ep[self.order[-2]]["est"])
                del self.ep[self.order[-3]]
        return self.ep[e]

    def _judge(self, e0: int, e1: int, len1: float) -> None:
        if e1 != e0 + 1:
            return
        a, b = self.ep[e0], self.ep[e1]
        len0 = b["est"] - a["est"]
        ok = np.isfinite(b["mn"]) & np.isfinite(a["mx"])
        self.checked += int(ok.sum())
        bad = ok & ((a["mx"] - a["est"]) / len0 > 1.0 - self.frac + 1e-12) & ((b["mn"] - b["est"]) / len1 < self.frac - 1e-12)
        self.violations += int(bad.sum())

    def update(self, grp: np.ndarray, ep: np.ndarray, k: np.ndarray, start: np.ndarray, end: np.ndarray) -> None:
        for e in np.unique(ep).tolist():             # epochs are non-decreasing along the stream
            m = ep == e
            A = self._arr(int(e), float(start[m][0]))
            np.maximum.at(A["mx"], grp[m], end[m])
            lit = m & (k <= LITERAL_SEAM_MAX_K)
            np.minimum.at(A["mn"], grp[lit], start[lit])

    def result(self, prefix_end: float, epoch_tokens: float) -> dict[str, Any]:
        if len(self.order) >= 2:
            last, prev = self.order[-1], self.order[-2]
            self._judge(prev, last, max(prefix_end - self.ep[last]["est"], epoch_tokens))
        return {"checked": self.checked, "violations": self.violations}


# --------------------------------------------------------------------------- driver


def assemble(corpus: str, plan: dict[str, Any], out_dir: str | None = None, check_only: bool = False) -> dict[str, Any]:
    t0 = time.time()
    seed = int(plan["seed"])
    bp = str(plan.get("budget_point", "10T"))
    rep = json.loads(json.dumps(DEFAULT_REPETITION))
    for k, v in (plan.get("repetition") or {}).items():
        rep[k] = v
    relaxed = bool(plan.get("relaxed_caps", True))
    spacing = {**rep["spacing"], **(plan.get("spacing") or {})}
    stages = plan["stages"]
    members_cfg = plan["members"]
    enabled = [m for m, c in members_cfg.items() if c.get("enabled", True)]
    disabled = sorted(set(members_cfg) - set(enabled))
    run_tokens = float(sum(s["tokens"] for s in stages))
    mps: dict[str, MemberPlan] = {}
    report: dict[str, Any] = {"members": {}, "disabled": disabled, "seed": seed, "budget_point": bp,
                              "relaxed_caps": relaxed, "ok": True, "problems": []}
    quotas: dict[str, list[int]] = {}
    auto: list[str] = []
    import tempfile
    sbase = plan.get("scratch_dir") or (out_dir if out_dir else None)
    if sbase:
        pathlib.Path(sbase).mkdir(parents=True, exist_ok=True)
    scratch = pathlib.Path(tempfile.mkdtemp(prefix=".assemble-", dir=sbase))
    for m in sorted(enabled):
        mp = MemberPlan(m, MemberBlocks.open(corpus, m), members_cfg[m])
        mp.budget_point = bp
        member_prepare(mp, rep, relaxed)
        mp.labs.idx = mp.labs.idx.astype(np.int32)
        _release(mp, scratch=scratch)           # sidecars re-read when the member's order is built; arrays parked
        mps[m] = mp
    dis = []
    for m in disabled:                           # dropped lanes: only their labels are read (work rescaling)
        try:
            dmb = MemberBlocks.open(corpus, m)
        except (OSError, ValueError):
            continue
        first, dg, dtok, _ = doc_view(dmb)
        dis.append((m, labels_of(dmb, first), dtok))
    report["work_budgets"] = global_work_budgets(mps, bp, rep, dis)
    if report["work_budgets"]["inconsistent_works"]:
        report["ok"] = False
        report["problems"].append(f"{report['work_budgets']['inconsistent_works']} works: label exposures exceed the "
                                  f"tier budget (per doc > max(1, E) or per work > max(n, E))")
    for m in sorted(enabled):
        mp = mps[m]
        info = member_rates(mp)
        report["members"][m] = info
        _release(mp, scratch=scratch)
        wb = mp.wb is not None                  # a work-budget member by ROLE (unlabelled documents keep rate 1)
        if wb and all(m not in s.get("shares", {}) for s in stages):
            auto.append(m)                  # run-uniform quota carved out of every stage before the shares
            mp.cfg = {**mp.cfg, "_auto": True}
            _reopen(mp, corpus)
            st0, _ = build_member_stream(mp, seed, 1.0, spacing)
            _release(mp)
            info["epoch_tokens_expected"] = info["epoch_tokens"]
            info["epoch_tokens"] = float(st0["tokens"].sum())     # realised (fractional rates drawn per epoch)
    carve = [sum(report["members"][m]["epoch_tokens"] * s["tokens"] / run_tokens for m in auto) for s in stages]
    for m in sorted(enabled):
        info = report["members"][m]
        if m in auto:
            tot = int(round(info["epoch_tokens"]))
            q = [int(tot * s["tokens"] // run_tokens) for s in stages]
            q[-1] += tot - sum(q)                       # quotas add up to exactly one pass of the work budget
            epochs = 1.0
        else:
            q = [int(round(float(s.get("shares", {}).get(m, 0.0)) * (float(s["tokens"]) - c)))
                 for s, c in zip(stages, carve)]
            mp = mps[m]
            lab = (~np.isnan(mp.work_x)) & (mp.doc_rate > 0) if mp.work_x is not None else None   # drops stay 0
            if lab is not None and lab.any() and sum(q) > 0:
                # work-budgeted documents inside a share member (an eso/minds document whose canonical copy lives
                # in a base member): their budget is a per-RUN exposure, the member's rate is per epoch, so with
                # E epochs they take rate x/E. E solves E * T_rest + X = quota (X = budgeted served tokens).
                X = float((mp.work_x[lab] * mp.doc_tokens[lab]).sum())
                T_rest = float((mp.doc_rate[~lab] * mp.doc_tokens[~lab]).sum())
                if T_rest <= 0 or sum(q) <= X:
                    report["ok"] = False
                    report["problems"].append(f"{m}: work budgets ({X:.0f} tokens) do not fit the member quota {sum(q)}")
                    E = 1.0
                else:
                    E = (sum(q) - X) / T_rest
                mp.doc_rate[lab] = mp.work_x[lab] / E
                mp._xc = None
                info["epoch_tokens"] = T_rest + X / E
                info["work_budget_in_share_member"] = {"docs": int(lab.sum()), "budget_tokens": X, "epochs": E}
            epochs = sum(q) / max(info["epoch_tokens"], 1.0)
        quotas[m] = q
        # anneal bound (PLAN section 5 rule 2): S3a + S3b serve at most min(cap, 3) member epochs, except the
        # cap-exempt esoteric reservations
        s3 = sum(qq for qq, st_ in zip(q, stages) if str(st_.get("name", "")).upper().startswith("S3"))
        if s3 and not mps[m].exempt:
            lim = min(mps[m].cap, 3.0)
            uniq = float(mps[m].doc_tokens[mps[m].doc_rate > 0].sum())     # member-mean epochs = served / unique
            if s3 / max(uniq, 1.0) > lim + 1e-9:
                report["ok"] = False
                report["problems"].append(f"{m}: S3 stages serve {s3 / max(uniq, 1.0):.2f} member epochs > {lim}")
        info.update(quotas=q, epochs=epochs, cap=mps[m].cap, cap_exempt=mps[m].exempt, auto_share=m in auto)
    for si, s in enumerate(stages):
        tot = sum(quotas[m][si] for m in enabled)
        if abs(tot - s["tokens"]) > max(1, 1e-6 * s["tokens"]) + len(enabled):
            report["problems"].append(f"stage {s['name']}: quotas sum to {tot}, stage has {s['tokens']} (shares must sum to 1)")
            report["ok"] = False
    fam_rows: list[tuple] = []
    fam_trav: list[tuple] = []
    work_served: dict[str, float] = {}         # repeated tokens served per work
    files: dict[str, dict] = {}
    gen = None
    if out_dir and not check_only:
        import uuid
        dd = pathlib.Path(out_dir)
        dd.mkdir(parents=True, exist_ok=True)
        gen = dd / f"gen-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:12]}"
        gen.mkdir()
    import resource
    for m, mp in mps.items():
        info = report["members"][m]
        _reopen(mp, corpus)
        if sum(quotas[m]) == 0:
            stream = np.zeros(0, ENTRY_DT)
            if gen is not None:
                files[m] = _write_member_order(gen, m, stream, mp, quotas[m])
            _release(mp)
            continue
        stream, st = build_member_stream(mp, seed, info["epochs"], spacing)
        staged = Staged(scratch / m).write(mp, stream, seed)
        s3f = [str(stg.get("name", "")).upper().startswith("S3") for stg in stages]
        s3_allowed = None
        if any(s3f) and not mp.exempt:
            s3_allowed = min(mp.cap, 3.0) * float(np.asarray(mp.doc_tokens)[np.asarray(mp.doc_rate) > 0].sum())
        cut = find_cuts(mp, staged, quotas[m], s3f, s3_allowed)
        if not cut["ok"]:
            report["ok"] = False
            report["problems"].append(f"{m}: stream has {cut['stream_tokens']} tokens < quota {sum(quotas[m])} "
                                      f"(or no traversal-complete cut reaches it)")
            staged.remove()
            _release(mp)
            continue
        cuts, clamp_tok = cut["cuts"], cut["clamp_tokens"]
        if s3_allowed is not None:                    # realised S3 tokens, from the final cuts
            cum_c = [0] + [cut["cum_at"][c_] for c_ in cuts]
            s3_real = sum(cum_c[i + 1] - cum_c[i] for i in range(len(stages)) if s3f[i])
            info["s3_realised_member_epochs"] = s3_real / max(1.0, s3_allowed / min(mp.cap, 3.0))
            info["s3_shortfall_tokens"] = cut["s3_shortfall"]
            if s3_real > s3_allowed + 1e-6:
                report["ok"] = False
                report["problems"].append(f"{m}: S3 stages serve {s3_real} tokens > bound {s3_allowed:.0f}")
        if clamp_tok > 0.01 * max(1, sum(quotas[m])):
            report["ok"] = False
            report["problems"].append(f"{m}: the per-document cap ends the member {clamp_tok} tokens short of its "
                                      f"quota (lower its share)")
        info["cap_clamp_tokens"] = clamp_tok
        n_used = cuts[-1] if cuts else 0
        # each stratum's share of the member epoch from the PLAN (rates x lengths), never from the consumed prefix
        kd_all = np.ceil(np.asarray(mp.doc_rate) - 1e-12).astype(np.int64)
        wtok = np.asarray(mp.doc_rate) * np.asarray(mp.doc_tokens)
        tot_w = float(wtok.sum())
        shares = {int(kk): float(wtok[kd_all == kk].sum()) / max(tot_w, 1.0) for kk in np.unique(kd_all) if kk > 0}
        # checks on the realised prefix, streamed from the staged order
        spa = SpacingAcc(mp.doc_gid.size)
        sea = SeamAcc(mp.mb.n_blocks, float(spacing["base_frac"]))
        counts = np.zeros(mp.doc_gid.size, np.int32)
        cut_tok = [0] + [cut["cum_at"][c] for c in cuts]
        egid, efam = mp.mb.e["e_gid"], mp.mb.e["e_family"]
        cum0, last_entry = 0, 0
        for a0, b0, c in staged.chunks(end=n_used):
            tok = c["tokens"].astype(np.int64)
            start_pos = cum0 + np.concatenate([[0], np.cumsum(tok)[:-1]]) if tok.size else np.zeros(0, np.int64)
            ent = c["entry"]
            d = mp.entry_doc[ent]
            sm = c["chunk"] == 0
            kd = kd_all[d]
            spa.update(d[sm], start_pos[sm], kd[sm])
            np.add.at(counts, d[sm], 1)
            oe = c["order_entry"]
            sea.update(stream["block"][oe].astype(np.int64), stream["epoch"][oe].astype(np.int64),
                       stream["k"][oe].astype(np.int64), start_pos.astype(np.float64), (start_pos + tok).astype(np.float64))
            ft, gt = efam[ent[sm]], egid[ent[sm]]
            km = ft != gt                              # documents of multi-document families (work ids)
            if km.any():
                ps = start_pos[sm][km]
                gpos = np.zeros(ps.size)
                g0 = 0.0
                for si, stg in enumerate(stages):      # traversal starts on an approximate GLOBAL token clock
                    q = max(1, quotas[m][si])
                    inside = (ps >= cut_tok[si]) & (ps < cut_tok[si + 1])
                    gpos[inside] = g0 + (ps[inside] - cut_tok[si]) * float(stg["tokens"]) / q
                    g0 += float(stg["tokens"])
                fam_trav.append((ft[km], gt[km], gpos))
            cum0 += int(tok.sum())
            last_entry = int(oe[-1]) + 1 if oe.size else last_entry
        spc = spa.result(info["epoch_tokens"], float(spacing["base_frac"]), shares)
        seam = sea.result(float(cum0), info["epoch_tokens"])
        del spa, sea
        orders_m = stream[:last_entry]
        staged.remove()
        if seam["violations"]:
            report["ok"] = False
            report["problems"].append(f"{m}: {seam['violations']} traversals break the literal seam rule")
        di = np.flatnonzero(counts)
        g, c = mp.doc_gid[di], counts[di].astype(np.int64)
        del counts
        ex_doc = np.asarray(mp.doc_exempt)[di] if mp.doc_exempt is not None else np.zeros(g.size, bool)
        dcap = np.asarray(mp.doc_cap)[di]
        over = (c > dcap + 1e-9) & ~ex_doc                      # esoteric-labelled docs are cap-exempt wherever they live
        fam = efam[mp.doc_first[di]]
        uf, fi = np.unique(fam, return_inverse=True)
        famc = np.bincount(fi, weights=c)
        wdoc = np.zeros(g.size, bool)
        if mp.doc_work:
            wdoc = np.isin(di, np.fromiter(mp.doc_work.keys(), dtype=np.int64))
        ex_doc = ex_doc | wdoc          # work-budget docs: a work's distinct translations are not one cap family
        fam_ex = np.zeros(uf.size, bool)
        np.logical_or.at(fam_ex, fi, ex_doc)
        fcap = np.full(uf.size, np.inf)
        np.minimum.at(fcap, fi, dcap)
        fam_over = (famc > fcap + 1e-9) & ~fam_ex
        info.update(stream_entries=int(stream.size), used_entries=last_entry, used_doc_entries=int(n_used),
                    stage_cuts=cuts, seam_check=seam, seam_swaps=st["seam_swaps"], seam_violations_left=st["seam_violations_left"],
                    strata_k=st["strata"], spacing=spc,
                    exposure={"max": int(c.max()) if c.size else 0, "mean_tokens": float(cum0 / max(1, int(np.asarray(mp.doc_tokens).sum()))),
                              "docs_over_cap": int(over.sum()), "families_over_cap": int(fam_over.sum()),
                              "hist": {str(int(a)): int(b) for a, b in zip(*np.unique(c, return_counts=True))}})
        if not spc["ok"]:
            report["ok"] = False
            report["problems"].append(f"{m}: spacing below floor {spc['by_k']}")
        # construction leftovers are informational: acceptance is decided on the REALISED order (seam_check on block
        # extents, spacing_report on document gaps), which is what training reads
        if over.any() or fam_over.any():
            report["ok"] = False
            report["problems"].append(f"{m}: {int(over.sum())} docs / {int(fam_over.sum())} families over cap {mp.cap}")
        if mp.doc_work is not None and mp.work_x is not None:     # realised per-work served tokens
            for dd_, cc in zip(di.tolist(), c.tolist()):
                w = mp.doc_work.get(dd_)
                if w is not None:
                    work_served[w] = work_served.get(w, 0.0) + max(0.0, float(cc) - 1.0) * float(mp.doc_tokens[dd_])
        # only families that can span documents (work ids; a family equal to its document's own gid is that document
        # alone and was fully checked above) are kept for the cross-member aggregation
        multi = np.isin(uf, fam[fam != g])
        fam_rows.append((uf[multi], famc[multi], fcap[multi], fam_ex[multi]))
        if gen is not None:
            files[m] = _write_member_order(gen, m, orders_m, mp, quotas[m])
        info["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
        del g, c, di, fam, uf, fi, stream, orders_m
        _release(mp, full=True)
    # a family's cap is shared ACROSS members (PLAN section 5): sum its exposures everywhere, compare with the
    # strictest cap among the non-exempt members holding it
    if fam_rows:
        F = np.concatenate([r[0] for r in fam_rows])
        C = np.concatenate([r[1] for r in fam_rows])
        CAP = np.where(np.concatenate([r[3] for r in fam_rows]), np.inf, np.concatenate([r[2] for r in fam_rows]))
        uf, fi = np.unique(F, return_inverse=True)
        tot = np.bincount(fi, weights=C)
        mincap = np.full(uf.size, np.inf)
        np.minimum.at(mincap, fi, CAP)
        bad = tot > mincap + 1e-9
        report["family_cap"] = {"families": int(uf.size), "over_cap": int(bad.sum()),
                                "multi_member_families": int((np.bincount(fi) > 1).sum())}
    if fam_trav:                           # cross-document family gaps (reported, not enforced: PLAN section 5 rule 3)
        F = np.concatenate([t[0] for t in fam_trav])
        G = np.concatenate([t[1] for t in fam_trav])
        P = np.concatenate([t[2] for t in fam_trav])
        o = np.lexsort((P, F))
        F, G, P = F[o], G[o], P[o]
        same = (F[1:] == F[:-1]) & (G[1:] != G[:-1])
        gaps = (P[1:] - P[:-1])[same]
        report["family_gaps_global_tokens"] = {"pairs": int(gaps.size), "min": float(gaps.min()) if gaps.size else None,
                                               "p1": float(np.percentile(gaps, 1)) if gaps.size else None,
                                               "note": "different documents of one family (translations, cross-member copies); approximate global clock"}
        if bad.any():
            report["ok"] = False
            report["problems"].append(f"{int(bad.sum())} families exceed their shared cap across members")
    caps_w = next((mp.work_caps for mp in mps.values() if mp.work_caps), {}) or {}
    over_w = {w: (work_served.get(w, 0.0), c["cap_tokens"]) for w, c in caps_w.items()
              if work_served.get(w, 0.0) > c["cap_tokens"] + c["max_doc"]}
    report["work_realised"] = {"works": len(work_served), "capped_works": len(caps_w), "over_cap": len(over_w),
                               "examples": dict(list(over_w.items())[:10]),
                               "note": "repeated tokens (beyond each document's first traversal) per work; may exceed the cap by at most one document (fractional draws)"}
    if over_w:
        report["ok"] = False
        report["problems"].append(f"{len(over_w)} works exceed their per-work token cap")
    report["seconds"] = time.time() - t0
    import shutil
    shutil.rmtree(scratch, ignore_errors=True)
    if gen is not None:
        # every attempt is its own immutable generation <out>/gen-<utc>-<uuid>/; only an accepted one is published,
        # by atomically replacing <out>/CURRENT; a rejected attempt leaves only REJECTED.json inside its own
        # generation (the previously accepted order, if any, stays served)
        import os
        import uuid
        d = pathlib.Path(out_dir)
        if report["ok"]:
            write_manifest(str(gen), plan, files, report)
            tmp = d / f".CURRENT.{uuid.uuid4().hex[:8]}"
            tmp.write_text(json.dumps({"generation": gen.name}) + "\n")
            os.replace(tmp, d / "CURRENT")
        else:
            for f in gen.glob("*.npy"):
                f.unlink()
            (gen / "REJECTED.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
        report["generation"] = gen.name
    return report


def resolve_order_dir(order_dir: str) -> pathlib.Path:
    """The accepted generation of an order directory (``CURRENT`` pointer), or the directory itself (flat layout)."""
    od = pathlib.Path(order_dir)
    cur = od / "CURRENT"
    if cur.exists():
        return od / json.loads(cur.read_text())["generation"]
    return od


def code_digest() -> dict[str, str]:
    here = pathlib.Path(__file__).resolve().parent
    return {f: hashlib.sha256((here / f).read_bytes()).hexdigest() for f in ("assembler.py", "blockfmt.py", "reader.py")
            if (here / f).exists()}


def _write_member_order(gen: pathlib.Path, m: str, order: np.ndarray, mp: MemberPlan, quota: list[int]) -> dict:
    p = gen / f"{m}.order.npy"
    tmp = gen / f"{m}.order.tmp.npy"
    np.save(tmp, order, allow_pickle=False)
    tmp.replace(p)
    r = gen / f"{m}.rate.npy"
    tmp = gen / f"{m}.rate.tmp.npy"
    np.save(tmp, np.asarray(mp.doc_rate, dtype=np.float64), allow_pickle=False)
    tmp.replace(r)
    return {"order": p.name, "order_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "rate": r.name, "rate_sha256": hashlib.sha256(r.read_bytes()).hexdigest(),
            "corpus_index_sha256": mp.mb.index_sha256 if mp.mb is not None else mp.index_sha256, "quotas": quota}


def write_manifest(out_dir: str, plan: dict[str, Any], files: dict[str, dict], report: dict[str, Any]) -> None:
    d = pathlib.Path(out_dir)
    sealed = {k: v for k, v in report.items() if k != "seconds"}      # wall-clock telemetry stays outside the seal
    sealed["members"] = {m: {k: v for k, v in i.items() if k != "peak_rss_gb"} for m, i in report["members"].items()}
    man = {"format": ORDER_FORMAT, "plan": plan, "members": files, "member_order": sorted(files),
           "code": code_digest(), "report": sealed}
    (d / "telemetry.json").write_text(json.dumps({"seconds": report.get("seconds"),
                                                  "peak_rss_gb": {m: i.get("peak_rss_gb") for m, i in report["members"].items()}})
                                      + "\n")
    body = json.dumps(man, indent=1, sort_keys=True, default=str)
    tmp = d / "manifest.json.tmp"
    tmp.write_text(body + "\n")
    tmp.replace(d / "manifest.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    plan = json.loads(pathlib.Path(a.plan).read_text())
    rep = assemble(a.corpus, plan, a.out or None, a.check_only)
    print(json.dumps({k: rep[k] for k in ("ok", "problems", "seconds")}, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
