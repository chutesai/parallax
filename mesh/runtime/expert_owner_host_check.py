"""Independent check of what expert owner hosts published.

Written from the fold's specification, not from the owner's code: it uses the
pure-NumPy primitives of ``mesh.runtime.expert_fold_oracle`` (wire decode,
fold step) and imports nothing from the kit's fold, controller or codec.

Inputs, and who they come from:

* evidence: the records each LEARNER wrote and signed with its own key for
  every item it delivered (the exact wire bytes);
* fold membership: for each fold, the identities of the evidence rows the
  OWNER says it folded, in the owner's journal.  Only identities are taken
  from the owner; the bytes folded here are the learners';
* published state: the hash of the parameters each LEARNER decoded from the
  relays for each version it installed.

The check recomputes every fold of every expert from the first version and
compares the parameters with what learners received.  It fails if the owner
folded something other than what it journalled (a contributor dropped,
scaled or swapped), folded evidence no learner signed, folded a row twice,
or folded a row that the rules do not admit.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mesh.runtime.expert_fold_oracle import (
    KitFoldSpec,
    decode_evidence_frame_independent,
    independent_census_cohort_member,
    independent_cohort_member,
    independent_kit_fold_step,
    verify_evidence_submission_signature,
)


def measured_library_order() -> dict[str, int]:
    """The order in which THIS machine's tensor library adds single precision numbers, as the two
    counts the fold specification takes: ``norm_lanes`` (``KitFoldSpec.clip_norm_lanes``, the norm of a
    contributor's matrix for the clip) and ``mean_lanes`` (``KitFoldSpec.scale_mean_lanes``, the mean
    of |master| of a scale update).  The owner takes both with one library call each and the order of
    that call's additions belongs to the library build (4 on an Apple arm64 build, 8 on the x86_64
    build of the Linux proof host); a check that recomputes an owner's fold bit for bit has to add in
    the order of the build that FOLDED.  Measured, not read from the library: the one candidate that
    reproduces the library's result on every probe (60 rows for the norm, 264 for the mean, lengths 1
    to 16,384).  Raises when no candidate or more than one fits: then this build's order is not one
    the specification restates, and no recomputation here can follow such an owner bit for bit.
    The thread count of the calling process is left as it was."""
    import torch

    from mesh.runtime.expert_fold_oracle import _kit_mean_abs_f32, _kit_row_norm_f32

    candidates = (1, 2, 4, 8, 16, 32, 64)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        rows = [torch.randn(size, generator=torch.Generator().manual_seed(size + t)) * 0.3
                for size in (1024, 4096, 16384) for t in range(20)]
        lib = [np.float32(r.reshape(1, -1).norm(dim=1)[0].item()) for r in rows]
        norm_fits = [lanes for lanes in candidates
                     if all(_kit_row_norm_f32(r.numpy(), lanes) == want for r, want in zip(rows, lib))]
        rows = [torch.randn(size, generator=torch.Generator().manual_seed(size * 10 + t)) * 0.3
                for size in list(range(1, 130)) + [1024, 4096, 16384] for t in range(2)]
        lib = [np.float32(r.abs().mean().item()) for r in rows]
        mean_fits = [lanes for lanes in candidates
                     if all(_kit_mean_abs_f32(r.numpy(), lanes, 1) == want for r, want in zip(rows, lib))]
    finally:
        torch.set_num_threads(before)
    if len(norm_fits) != 1 or len(mean_fits) != 1:
        import platform as _platform
        raise ValueError(
            f"the tensor library of this machine (torch={getattr(torch, '__version__', '?')}, "
            f"arch={_platform.machine()}) follows {norm_fits or 'none'} of the restated orders for a "
            f"norm and {mean_fits or 'none'} for a mean: its order cannot be named by one count "
            f"(host production owner slots on a verified CPU build, pass --library-lanes when checking "
            f"another host's folds, or use sealed MESH_EVL_OWNER_HOST_FOLD_ARITH=1 once promoted)"
        )
    return {"norm_lanes": int(norm_fits[0]), "mean_lanes": int(mean_fits[0])}


class CensusCohortCheck:
    """The cohort of every folded row, recomputed from the validators' signed learner census.

    ``rule``: the sealed numbers (``sample_k``, ``oversample_milli``, ``redraw_epochs``).
    ``verify(raw) -> (epoch, learners, prev_learners)`` checks the sealed validator quorum on a
    census record and raises when it does not hold (the caller builds it from the run object).

    What an owner's journal entry must carry (``entry["census"]``): ``epoch``, the census epoch
    the owner held as it made the version; ``rows``, for each folded row in order the census
    epoch the row was admitted at; ``records``, ``[epoch, signed record]`` for each such epoch.
    The rule checked, per row of base version ``b`` admitted at epoch ``E``: the record of ``E``
    carries the quorum; ``start(b) <= E <= epoch of this entry``, where ``start(b)`` is the
    ``epoch`` of the entry that made version ``b`` (1 for the first version); the row's sender is
    in the cohort at the record's count, or at the count of the census before it, after
    ``(E - start(b)) // redraw_epochs`` re-draws.  An owner cannot widen a cohort by its own word:
    the epochs it names must be signed, and a version's start is the epoch it named itself when
    it made the version."""

    def __init__(self, *, sample_k: int, oversample_milli: int, redraw_epochs: int,
                 verify: Callable[[bytes], tuple[int, int, int]]) -> None:
        self.sample_k, self.oversample_milli = int(sample_k), int(oversample_milli)
        self.redraw_epochs = max(1, int(redraw_epochs))
        self._verify = verify
        self._seen: dict[bytes, tuple[int, int, int] | None] = {}
        self.rows_checked = 0
        self.records_verified = 0
        self.rows_by_redraws: dict[int, int] = {}

    def begin_key(self) -> dict[int, int]:
        return {0: 1}

    def entry_epoch(self, entry: Mapping[str, Any], starts: dict[int, int], *, new_version: int, wire_key: str,
                    div: list) -> int:
        """Note the census epoch at which ``entry`` made ``new_version``; 0 (and a divergence) when
        the entry names none or names one older than the epoch of the version before."""
        c = entry.get("census")
        epoch = int((c or {}).get("epoch", 0) or 0) if isinstance(c, Mapping) else 0
        if epoch < 1:
            div.append({"kind": "FOLD_WITHOUT_CENSUS_EPOCH", "wire_key": wire_key, "version": int(new_version)})
            return 0
        if epoch < max(starts.values()):
            div.append({"kind": "CENSUS_EPOCH_WENT_BACK", "wire_key": wire_key, "version": int(new_version),
                        "detail": f"{epoch} after {max(starts.values())}"})
        starts[int(new_version)] = epoch
        return epoch

    def _record(self, raw: bytes) -> tuple[int, int, int] | None:
        key = hashlib.sha256(bytes(raw)).digest()
        if key not in self._seen:
            try:
                got = self._verify(bytes(raw))
                self._seen[key] = (int(got[0]), int(got[1]), int(got[2]))
                self.records_verified += 1
            except Exception:  # noqa: BLE001 - a record without the quorum proves nothing
                self._seen[key] = None
        return self._seen[key]

    def check_row(self, entry: Mapping[str, Any], n: int, *, layer: int, expert: int, base_version: int,
                  composer_id: int, entry_epoch: int, starts: Mapping[int, int], wire_key: str, version: int,
                  div: list) -> None:
        c = entry.get("census") if isinstance(entry.get("census"), Mapping) else {}
        row_epochs = list(c.get("rows") or ())
        epoch = int(row_epochs[n]) if n < len(row_epochs) else 0
        where = {"wire_key": wire_key, "version": int(version)}
        if epoch < 1:
            div.append(dict(where, kind="ROW_WITHOUT_CENSUS_EPOCH", detail=str(composer_id)))
            return
        record = None
        for pair in c.get("records") or ():
            if isinstance(pair, (list, tuple)) and len(pair) == 2 and int(pair[0]) == epoch:
                record = self._record(bytes.fromhex(pair[1]) if isinstance(pair[1], str) else bytes(pair[1]))
                break
        if record is None or record[0] != epoch:
            div.append(dict(where, kind="CENSUS_RECORD_NOT_SIGNED", detail=f"epoch {epoch}"))
            return
        start = starts.get(int(base_version))
        if start is None:
            div.append(dict(where, kind="ROW_OF_A_VERSION_WITHOUT_A_START_EPOCH", detail=f"v{base_version}"))
            return
        if epoch < start or (entry_epoch and epoch > entry_epoch):
            div.append(dict(where, kind="ROW_CENSUS_EPOCH_OUT_OF_ORDER",
                            detail=f"row at {epoch}, version began at {start}, folded at {entry_epoch}"))
            return
        redraws = (epoch - start) // self.redraw_epochs
        self.rows_checked += 1
        self.rows_by_redraws[redraws] = self.rows_by_redraws.get(redraws, 0) + 1
        counts = (record[1],) if epoch == 1 else (record[1], record[2])
        if not any(independent_census_cohort_member(
            layer=layer, expert=expert, base_version=base_version, composer_id=composer_id,
            sample_k=self.sample_k, oversample_milli=self.oversample_milli, learners=n_learners, redraws=redraws,
        ) for n_learners in counts):
            div.append(dict(where, kind="ROW_NOT_IN_COHORT",
                            detail=f"{composer_id} at census epoch {epoch} ({record[1]} learners, {redraws} re-draws)"))

    def summary(self) -> dict[str, Any]:
        return {"rows_checked": self.rows_checked, "records_verified": self.records_verified,
                "rows_by_redraws": {str(k): v for k, v in sorted(self.rows_by_redraws.items())}}


def census_check_for_run_object(run_object: Mapping[str, Any]) -> CensusCohortCheck | None:
    """The cohort check for a run that seals the learner census, else None.  Taken from the census
    module: the sealed numbers and the verification of the validator quorum on a record (the
    membership rule itself is this module's own, ``independent_census_cohort_member``)."""
    from mesh.runtime import expert_census as _census

    rule = _census.census_policy(run_object)
    if rule is None:
        return None
    ro = dict(run_object)

    def verify(raw: bytes) -> tuple[int, int, int]:
        c = _census.verify_census_bytes(raw, run_object=ro)
        return c.epoch, c.learners, c.prev_learners

    return CensusCohortCheck(sample_k=rule.sample_k, oversample_milli=rule.oversample_milli,
                             redraw_epochs=rule.redraw_epochs, verify=verify)


def evidence_id_of_manifest(man: Mapping[str, Any], wire_key: str) -> str:
    """The identity an owner's journal uses for one evidence row, rebuilt from the row's own manifest."""
    return (
        f"{man['run_id']}:{int(man['membership_epoch'])}:{wire_key}:"
        f"{int(man['composer_id'])}:{int(man['base_version'])}:{int(man['snapshot_sequence'])}"
    )


def codes_hash(codes: Sequence[np.ndarray]) -> str:
    flat = np.concatenate([np.ascontiguousarray(c, dtype=np.int8).reshape(-1) for c in codes])
    return hashlib.sha256(flat.tobytes()).hexdigest()


def genesis_state(layer: int, expert: int, inter: int, d_in: int) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """The owner hosts' placeholder first version, restated here from its rule."""
    up = np.zeros((inter, d_in), dtype=np.int8)
    dn = np.zeros((d_in, inter), dtype=np.int8)
    p = (int(layer) * 31 + int(expert) * 7) % 4
    up[:, p::4] = 1
    up[:, (p + 1) % 4::4] = -1
    dn[:, (p + 2) % 4::4] = -1
    dn[:, (p + 3) % 4::4] = 1
    codes = [up, dn]
    masters = [c.astype(np.float32) * np.float32(0.125) for c in codes]
    return masters, codes, [0.125, 0.125]


@dataclass
class OwnerHostCheckReport:
    exact: bool = False
    keys_checked: int = 0
    keys_folded: int = 0
    folds_recomputed: int = 0
    keyframe_version_steps: int = 0
    rows_folded: int = 0
    rows_reanchored: int = 0
    parameters_changed: int = 0
    signatures_verified: int = 0
    signatures_failed: int = 0
    versions_compared_with_learners: int = 0
    versions_recomputed: int = 0
    last_versions_not_seen_by_a_learner: int = 0
    learner_comparisons: int = 0
    census_cohort: dict[str, Any] | None = None
    divergences: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["divergences"] = list(self.divergences[:50])
        d["divergence_count"] = len(self.divergences)
        return d


def check_owner_host_folds(
    *,
    spec: KitFoldSpec,
    slots: int,
    keys: Sequence[tuple[int, int]],
    folds_by_key: Mapping[str, Sequence[Mapping[str, Any]]],
    signed_records: Sequence[Mapping[str, Any]],
    learner_pubkeys: Mapping[int, str],
    learner_code_hashes: Mapping[int, Mapping[str, Mapping[str, str]]],
    sample_k: int = 0,
    fleet_size: int = 1,
    reanchor_lag: int = 2,
    require_parameter_change: bool = True,
    progress: Callable[[str], None] | None = None,
    first_version: Callable[[int, int], tuple[list[np.ndarray], list[np.ndarray], list[float]]] | None = None,
    participant_pubkeys: Mapping[str, str] | None = None,
    census: CensusCohortCheck | None = None,
) -> OwnerHostCheckReport:
    """``folds_by_key[wire_key]`` is the owner's ordered list of ``{"new_version", "evidence_ids"}``
    (and ``"rekey": True`` for a version step without a fold).  With ``census`` (a run that seals
    the learner census) each entry also carries the journal's ``"census"`` and every row's cohort
    is recomputed from the signed census instead of ``sample_k`` and ``fleet_size``.
    ``learner_code_hashes[composer][wire_key][str(version)]`` is the hash of the parameters that
    learner decoded for that version."""
    rep = OwnerHostCheckReport()
    div = rep.divergences

    # 1. Learners' signed evidence, indexed by the identity rebuilt from each row's own manifest.
    rows_by_id: dict[str, tuple[int, int, int, np.ndarray]] = {}
    for rec in signed_records:
        if participant_pubkeys is not None:
            # A learner's composer id changes when its session is reopened, and a freed id is
            # leased to another learner: the key is looked up by the participant the record
            # names (a participant id is the hash of its key; the caller checked that).
            pk = participant_pubkeys.get(str(rec.get("participant_id", "")))
            ok, err, raw = verify_evidence_submission_signature(rec, {int(rec.get("composer_id", -1)): pk} if pk else {})
        else:
            ok, err, raw = verify_evidence_submission_signature(rec, learner_pubkeys)
        if not ok:
            rep.signatures_failed += 1
            div.append({"kind": "SIGNATURE_INVALID", "wire_key": str(rec.get("wire_key", "")), "detail": err})
            continue
        rep.signatures_verified += 1
        try:
            man, vec = decode_evidence_frame_independent(raw, prefix_elements=0)
        except Exception as exc:  # noqa: BLE001
            div.append({"kind": "EVIDENCE_UNDECODABLE", "wire_key": str(rec.get("wire_key", "")), "detail": repr(exc)[:160]})
            continue
        cid = int(rec["composer_id"])
        if int(man["composer_id"]) != cid:
            div.append({"kind": "EVIDENCE_NAMES_ANOTHER_LEARNER", "wire_key": str(rec["wire_key"]), "detail": f"{man['composer_id']} != {cid}"})
            continue
        eid = evidence_id_of_manifest(man, str(rec["wire_key"]))
        rows_by_id[eid] = (cid, int(man["base_version"]), int(man["assignment_count"]), vec)

    # 2. Recompute every fold of every expert from the first version.
    hashes: dict[str, dict[int, str]] = {}
    used: set[str] = set()
    for layer, expert in keys:
        wk = f"moe{int(layer)}.expert{int(expert)}"
        # The first version: the run's sealed genesis bank when the caller gives it
        # (``first_version(layer, expert) -> masters, codes, scales``), else the placeholder.
        if first_version is not None:
            masters, codes, alphas = first_version(int(layer), int(expert))
        else:
            masters, codes, alphas = genesis_state(layer, expert, spec.inter, spec.d_in)
        anchors: dict[int, np.ndarray] = {}
        version = 0
        hashes[wk] = {0: codes_hash(codes)}
        rep.keys_checked += 1
        owner_id = int(expert) % int(slots)
        folds = list(folds_by_key.get(wk) or ())
        if folds:
            rep.keys_folded += 1
        broken = False
        starts = census.begin_key() if census is not None else {}
        for n, fold in enumerate(folds):
            want_v = int(fold["new_version"])
            if want_v != version + 1:
                div.append({"kind": "FOLD_VERSION_GAP", "wire_key": wk, "detail": f"fold {n} makes v{want_v} from v{version}"})
                broken = True
                break
            fold_epoch = (census.entry_epoch(fold, starts, new_version=want_v, wire_key=wk, div=div)
                          if census is not None else 0)
            if fold.get("rekey"):
                # A version step the owner made without a fold (a repair
                # keyframe): the parameters must be exactly the previous version's.
                if fold.get("evidence_ids"):
                    div.append({"kind": "KEYFRAME_STEP_CLAIMS_EVIDENCE", "wire_key": wk, "version": want_v})
                version = want_v
                hashes[wk][version] = hashes[wk][version - 1]
                rep.keyframe_version_steps += 1
                continue
            rows = []
            seen_cids: set[int] = set()
            for row_n, eid in enumerate(fold["evidence_ids"]):
                eid = str(eid)
                row = rows_by_id.get(eid)
                if row is None:
                    div.append({"kind": "FOLDED_EVIDENCE_NO_LEARNER_SIGNED", "wire_key": wk, "detail": eid, "version": want_v})
                    broken = True
                    continue
                if eid in used:
                    div.append({"kind": "EVIDENCE_FOLDED_TWICE", "wire_key": wk, "detail": eid, "version": want_v})
                used.add(eid)
                cid, bv, count, vec = row
                if cid in seen_cids:
                    div.append({"kind": "TWO_ROWS_FROM_ONE_LEARNER_IN_A_FOLD", "wire_key": wk, "detail": str(cid), "version": want_v})
                seen_cids.add(cid)
                if bv > version or version - bv > int(reanchor_lag):
                    div.append({"kind": "ROW_OUTSIDE_VERSION_WINDOW", "wire_key": wk, "detail": f"row v{bv} folded at v{version}", "version": want_v})
                if census is not None:
                    census.check_row(fold, row_n, layer=int(layer), expert=int(expert), base_version=bv,
                                     composer_id=cid, entry_epoch=fold_epoch, starts=starts, wire_key=wk,
                                     version=want_v, div=div)
                elif sample_k > 0 and cid != owner_id and not independent_cohort_member(
                    layer=int(layer), expert=int(expert), base_version=bv, composer_id=cid,
                    owner_id=owner_id, sample_k=int(sample_k), fleet_size=int(fleet_size),
                ):
                    div.append({"kind": "ROW_NOT_IN_COHORT", "wire_key": wk, "detail": str(cid), "version": want_v})
                if bv < version:
                    rep.rows_reanchored += 1
                rows.append(row)
            if broken:
                break
            masters, codes, alphas, changed = independent_kit_fold_step(
                masters=masters, prev_codes=codes, prev_alphas=alphas, anchors=anchors,
                accepted_rows=rows, current_version=version, spec=spec,
            )
            version = want_v
            hashes[wk][version] = codes_hash(codes)
            rep.folds_recomputed += 1
            rep.rows_folded += len(rows)
            rep.parameters_changed += int(changed)
            if require_parameter_change and rows and int(changed) == 0:
                div.append({"kind": "FOLD_CHANGED_NO_PARAMETER", "wire_key": wk, "version": want_v})
        if progress is not None:
            progress(f"{wk}: {len(folds)} folds recomputed")

    # 3. Compare with what learners decoded from the relays.
    compared: set[tuple[str, int]] = set()
    for cid, by_key in learner_code_hashes.items():
        for wk, by_version in by_key.items():
            if wk not in hashes:
                continue
            for v_str, h in by_version.items():
                v = int(v_str)
                want = hashes[wk].get(v)
                if want is None:
                    div.append({"kind": "LEARNER_HOLDS_VERSION_NO_FOLD_EXPLAINS", "wire_key": wk, "version": v, "learner": int(cid)})
                    continue
                rep.learner_comparisons += 1
                compared.add((wk, v))
                if h != want:
                    div.append({"kind": "PARAMETERS_DIFFER", "wire_key": wk, "version": v, "learner": int(cid),
                                "detail": f"learner decoded {h[:16]}, recomputed {want[:16]}"})
    rep.versions_compared_with_learners = len(compared)
    # A last version no learner pulled before the run stopped cannot be compared: counted, not hidden.
    rep.last_versions_not_seen_by_a_learner = sum(
        1 for wk, by_v in hashes.items() if max(by_v) > 0 and (wk, max(by_v)) not in compared
    )
    rep.versions_recomputed = sum(len(by_v) - 1 for by_v in hashes.values())
    if census is not None:
        rep.census_cohort = census.summary()
    rep.exact = not div and rep.signatures_failed == 0
    return rep


def check_folds_from_journal_rows(
    *,
    spec: KitFoldSpec,
    keys: Sequence[tuple[int, int]],
    journal_by_key: Mapping[str, Sequence[Mapping[str, Any]]],
    first_version: Callable[[int, int], tuple[list[np.ndarray], list[np.ndarray], list[float]]],
    reanchor_lag: int = 2,
    census: CensusCohortCheck | None = None,
    resume: Mapping[str, Sequence[Any]] | None = None,
    final: dict[str, tuple] | None = None,
) -> tuple[dict[str, dict[int, tuple[list[np.ndarray], list[float]]]], dict[str, Any]]:
    """``resume[wire_key] = (masters, codes, alphas, anchors, version)``: the check's own state of an
    expert after a version it verified earlier (mesh/runtime/expert_owner_host_verified.py); that
    expert is recomputed from there instead of from its first version, so journal records at or below
    that version are not needed.  ``final``: filled with the same tuple for every expert as this pass
    leaves it.  Both absent: as before.

    Recompute every journalled fold of every expert from its first version with the pure-NumPy
    fold of ``expert_fold_oracle``, taking the evidence BYTES from the owner's journal.

    For a run whose learners keep no signed record of what they sent (the kit's native learner host
    keeps none): the recomputation is independent of the owner's fold code, the evidence is not
    independent of the owner's word.  A row is decoded from its own bytes (its digest is checked by
    the decoder) and must name the expert it is folded into; ``check_owner_host_folds`` is the
    check that also takes the rows from the learners.

    ``journal_by_key[wire_key]`` is the ordered list of the owner's journal entries
    (``{"new_version", "rows": [bytes], "rekey"}``).  Returns ``(states, report)``:
    ``states[wire_key][version] = (codes, alphas)`` and counts with a list of divergences."""
    states: dict[str, dict[int, tuple[list[np.ndarray], list[float]]]] = {}
    rep: dict[str, Any] = {"keys_checked": 0, "keys_folded": 0, "folds_recomputed": 0, "rows_folded": 0,
                           "keyframe_version_steps": 0, "parameters_changed": 0, "contributors": {}, "divergences": []}
    div = rep["divergences"]
    for layer, expert in keys:
        wk = f"moe{int(layer)}.expert{int(expert)}"
        resumed = (resume or {}).get(wk)
        if resumed is not None:
            masters = [np.array(m, copy=True) for m in resumed[0]]
            codes = [np.array(c, copy=True) for c in resumed[1]]
            alphas = [float(a) for a in resumed[2]]
            anchors = {int(c): np.array(r, copy=True) for c, r in dict(resumed[3]).items()}
            version = int(resumed[4])
        else:
            masters, codes, alphas = first_version(int(layer), int(expert))
            anchors = {}
            version = 0
        states[wk] = {version: ([np.array(c, copy=True) for c in codes], [float(a) for a in alphas])}
        rep["keys_checked"] += 1
        entries = [e for e in (journal_by_key.get(wk) or ()) if int(e["new_version"]) > version]
        if entries:
            rep["keys_folded"] += 1
        starts = census.begin_key() if census is not None else {}
        for n, entry in enumerate(entries):
            want_v = int(entry["new_version"])
            if want_v != version + 1:
                div.append({"kind": "FOLD_VERSION_GAP", "wire_key": wk, "detail": f"entry {n} makes v{want_v} from v{version}"})
                break
            entry_epoch = (census.entry_epoch(entry, starts, new_version=want_v, wire_key=wk, div=div)
                           if census is not None else 0)
            if entry.get("rekey"):
                if entry.get("rows"):
                    div.append({"kind": "KEYFRAME_STEP_CLAIMS_EVIDENCE", "wire_key": wk, "version": want_v})
                version = want_v
                states[wk][version] = states[wk][version - 1]
                rep["keyframe_version_steps"] += 1
                continue
            rows, seen = [], set()
            bad = False
            for row_n, raw in enumerate(entry.get("rows") or ()):
                try:
                    man, vec = decode_evidence_frame_independent(bytes(raw), prefix_elements=0)
                except Exception as exc:  # noqa: BLE001
                    div.append({"kind": "EVIDENCE_UNDECODABLE", "wire_key": wk, "version": want_v, "detail": repr(exc)[:160]})
                    bad = True
                    continue
                key = man.get("key") or {}
                row_wk = str(man.get("wire_key") or (f"moe{int(key['layer_index'])}.expert{int(key['expert_id'])}"
                                                      if "layer_index" in key and "expert_id" in key else ""))
                if row_wk and row_wk != wk:
                    div.append({"kind": "ROW_OF_ANOTHER_EXPERT", "wire_key": wk, "version": want_v, "detail": row_wk})
                    bad = True
                    continue
                cid, bv = int(man["composer_id"]), int(man["base_version"])
                if cid in seen:
                    div.append({"kind": "TWO_ROWS_FROM_ONE_LEARNER_IN_A_FOLD", "wire_key": wk, "version": want_v, "detail": str(cid)})
                seen.add(cid)
                if bv > version or version - bv > int(reanchor_lag):
                    div.append({"kind": "ROW_OUTSIDE_VERSION_WINDOW", "wire_key": wk, "version": want_v,
                                "detail": f"row v{bv} folded at v{version}"})
                if census is not None:
                    census.check_row(entry, row_n, layer=int(layer), expert=int(expert), base_version=bv,
                                     composer_id=cid, entry_epoch=entry_epoch, starts=starts, wire_key=wk,
                                     version=want_v, div=div)
                rows.append((cid, bv, int(man["assignment_count"]), vec))
                rep["contributors"][str(cid)] = int(rep["contributors"].get(str(cid), 0)) + 1
            if bad:
                break
            masters, codes, alphas, changed = independent_kit_fold_step(
                masters=masters, prev_codes=codes, prev_alphas=alphas, anchors=anchors,
                accepted_rows=rows, current_version=version, spec=spec,
            )
            version = want_v
            states[wk][version] = ([np.array(c, copy=True) for c in codes], [float(a) for a in alphas])
            rep["folds_recomputed"] += 1
            rep["rows_folded"] += len(rows)
            rep["parameters_changed"] += int(changed)
        if final is not None:
            final[wk] = (masters, codes, alphas, anchors, version)
    if census is not None:
        rep["census_cohort"] = census.summary()
    return states, rep


def load_jsonl(path) -> list[dict[str, Any]]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out
