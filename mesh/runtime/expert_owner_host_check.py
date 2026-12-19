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
    independent_cohort_member,
    independent_kit_fold_step,
    verify_evidence_submission_signature,
)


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
) -> OwnerHostCheckReport:
    """``folds_by_key[wire_key]`` is the owner's ordered list of ``{"new_version", "evidence_ids"}``
    (and ``"rekey": True`` for a version step without a fold).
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
        for n, fold in enumerate(folds):
            want_v = int(fold["new_version"])
            if want_v != version + 1:
                div.append({"kind": "FOLD_VERSION_GAP", "wire_key": wk, "detail": f"fold {n} makes v{want_v} from v{version}"})
                broken = True
                break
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
            for eid in fold["evidence_ids"]:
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
                if sample_k > 0 and cid != owner_id and not independent_cohort_member(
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
    rep.exact = not div and rep.signatures_failed == 0
    return rep


def check_folds_from_journal_rows(
    *,
    spec: KitFoldSpec,
    keys: Sequence[tuple[int, int]],
    journal_by_key: Mapping[str, Sequence[Mapping[str, Any]]],
    first_version: Callable[[int, int], tuple[list[np.ndarray], list[np.ndarray], list[float]]],
    reanchor_lag: int = 2,
) -> tuple[dict[str, dict[int, tuple[list[np.ndarray], list[float]]]], dict[str, Any]]:
    """Recompute every journalled fold of every expert from its first version with the pure-NumPy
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
        masters, codes, alphas = first_version(int(layer), int(expert))
        anchors: dict[int, np.ndarray] = {}
        version = 0
        states[wk] = {0: ([np.array(c, copy=True) for c in codes], [float(a) for a in alphas])}
        rep["keys_checked"] += 1
        entries = list(journal_by_key.get(wk) or ())
        if entries:
            rep["keys_folded"] += 1
        for n, entry in enumerate(entries):
            want_v = int(entry["new_version"])
            if want_v != version + 1:
                div.append({"kind": "FOLD_VERSION_GAP", "wire_key": wk, "detail": f"entry {n} makes v{want_v} from v{version}"})
                break
            if entry.get("rekey"):
                if entry.get("rows"):
                    div.append({"kind": "KEYFRAME_STEP_CLAIMS_EVIDENCE", "wire_key": wk, "version": want_v})
                version = want_v
                states[wk][version] = states[wk][version - 1]
                rep["keyframe_version_steps"] += 1
                continue
            rows, seen = [], set()
            bad = False
            for raw in entry.get("rows") or ():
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
