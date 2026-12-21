"""How far the independent check has verified an owner slot, and the check's own saved state.

Why.  The check (mesh/runtime/expert_owner_host_check.py) recomputes every fold from the journal of
whichever host holds a slot.  A holder that deletes journal the check has not read makes the check
impossible; a holder that never deletes (``--journal-history keep``) grows by the cohort's rows of
every fold for the life of the run, and a standby's first copy carries all of it.

So, under ``--journal-history verified``:

* the check keeps ITS OWN state of every expert it has verified (masters, codes, scales, the kept row
  of every contributor, the version) in files of its own, resumes from them, and so never needs a
  journal record twice;
* after a pass with no divergence it states, per slot, the version of every expert it has verified,
  signed with the one sealed validator key of the host it runs on, in the control store
  (``owner-hosts/check-verified/<slot>``);
* a holder deletes a journal file only when its own checkpoint covers it (as before), every entry in it
  is at or below the verified version of its expert, and every standby of the slot's in-sync set has
  compacted past it; a standby's compaction deletes by the first two.  Without a statement nothing is
  deleted: ``verified`` then behaves as ``keep``.

The statement is checked against the sealed validator set of the run object.  It says what one
validator's check verified; it is not a quorum.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from mesh.wire import cbor

PREFIX_VERIFIED = "owner-hosts/check-verified/"
DOMAIN_VERIFIED = b"mesh/expert/owner-host-check-verified/v1\x00"


def _partition(run_id: str):
    from mesh.runtime.expert_owner_hosts import _partition as part

    return part(run_id)


def sign_verified(*, run_id: str, slot: int, versions: Mapping[str, int], validator_id: str, validator_seed: bytes) -> bytes:
    from nacl.signing import SigningKey

    body = {"v": 1, "run_id": str(run_id), "slot": int(slot), "validator_id": str(validator_id),
            "versions": {str(k): int(v) for k, v in sorted(versions.items())}, "signed_at_ms": int(time.time() * 1000)}
    sig = SigningKey(bytes(validator_seed)).sign(DOMAIN_VERIFIED + cbor.encode(body)).signature
    return cbor.encode({"body": body, "sig": bytes(sig)})


def verify_verified(raw: bytes, *, run_object: Mapping[str, Any], slot: int) -> dict[str, int]:
    """The verified version of every expert the statement names; raises ValueError when it is not the
    statement of a sealed validator of this run for this slot."""
    from nacl.signing import VerifyKey

    from mesh.control import open_admission as _OA

    obj = cbor.decode(bytes(raw))
    body, sig = obj["body"], obj["sig"]
    if (type(body) is not dict or set(body) != {"v", "run_id", "slot", "validator_id", "versions", "signed_at_ms"}
            or body["v"] != 1 or body["run_id"] != str(run_object["run_id"]) or body["slot"] != int(slot)
            or type(body["versions"]) is not dict):
        raise ValueError("fields")
    vmap, _threshold, _policy = _OA.validator_map(dict(run_object))
    key = vmap.get(str(body["validator_id"]))
    if key is None:
        raise ValueError("not a sealed validator")
    VerifyKey(bytes(key)).verify(DOMAIN_VERIFIED + cbor.encode(body), bytes(sig))
    return {str(k): int(v) for k, v in body["versions"].items()}


def write_verified(store: Any, *, run_object: Mapping[str, Any], slot: int, versions: Mapping[str, int],
                   validator_id: str, validator_seed: bytes) -> None:
    """Store the statement; a version already stated is never lowered."""
    from mesh.control.client import Cmp, Put

    key = _partition(str(run_object["run_id"])).key(f"{PREFIX_VERIFIED}{int(slot)}")
    for _ in range(16):
        row, _rev = store.get(key)
        merged = {str(k): int(v) for k, v in versions.items()}
        if row is not None:
            try:
                for wk, v in verify_verified(row.value, run_object=run_object, slot=slot).items():
                    merged[wk] = max(int(v), int(merged.get(wk, 0)))
            except Exception:  # noqa: BLE001 - a record that does not verify is replaced
                pass
        raw = sign_verified(run_id=str(run_object["run_id"]), slot=slot, versions=merged,
                            validator_id=validator_id, validator_seed=validator_seed)
        compare = Cmp(key, "MOD", "EQUAL", int(row.mod_revision)) if row is not None else Cmp(key, "CREATE", "EQUAL", 0)
        if getattr(store.txn([compare], [Put(key, raw)]), "succeeded", False):
            return
    raise RuntimeError(f"slot {slot}: the verified statement could not be written")


def read_verified(store: Any, run_object: Mapping[str, Any], slot: int) -> dict[str, int]:
    """``{wire_key: verified version}``; empty when there is no statement or it does not verify."""
    try:
        row, _rev = store.get(_partition(str(run_object["run_id"])).key(f"{PREFIX_VERIFIED}{int(slot)}"))
        if row is None:
            return {}
        return verify_verified(row.value, run_object=run_object, slot=slot)
    except Exception:  # noqa: BLE001 - no usable statement: nothing is verified
        return {}


def file_max_versions(path: Path) -> dict[str, int]:
    """The newest version each expert reaches in one journal file."""
    from mesh.runtime.expert_owner_host import FoldJournal

    out: dict[str, int] = {}
    recs, _valid = FoldJournal._read_file(Path(path))
    for r in recs:
        if r.get("kind", "fold") != "fold":
            continue
        wk = str(r["wire_key"])
        out[wk] = max(int(r["new_version"]), out.get(wk, 0))
    return out


def all_at_or_below(file_versions: Mapping[str, int], reached: Mapping[str, int]) -> bool:
    return all(int(v) <= int(reached.get(wk, 0)) for wk, v in file_versions.items())


# ------------------------------------------------------- the check's own state

def save_check_state(state_dir: Path, wire_key: str, state: Sequence[Any]) -> None:
    """``state``: ``(masters, codes, alphas, anchors, version)`` as the check holds them after a version."""
    masters, codes, alphas, anchors, version = state
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    ids = [int(c) for c in anchors]          # in the check's own order: it forgets the oldest contributor first
    arrays = {f"master_{i}": np.asarray(m) for i, m in enumerate(masters)}
    arrays.update({f"code_{i}": np.asarray(c) for i, c in enumerate(codes)})
    arrays.update({f"anchor_{n}": np.asarray(anchors[c]) for n, c in enumerate(ids)})
    arrays.update(alphas=np.asarray([float(a) for a in alphas], dtype=np.float64), version=np.asarray([int(version)]),
                  anchor_ids=np.asarray(ids, dtype=np.int64), n_masters=np.asarray([len(masters)]),
                  n_codes=np.asarray([len(codes)]))
    tmp = state_dir / f"{wire_key}.npz.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    tmp.replace(state_dir / f"{wire_key}.npz")


def load_check_state(state_dir: Path, wire_key: str):
    path = Path(state_dir) / f"{wire_key}.npz"
    if not path.is_file():
        return None
    with np.load(path) as z:
        masters = [np.array(z[f"master_{i}"]) for i in range(int(z["n_masters"][0]))]
        codes = [np.array(z[f"code_{i}"]) for i in range(int(z["n_codes"][0]))]
        anchors = {int(c): np.array(z[f"anchor_{n}"]) for n, c in enumerate(z["anchor_ids"].tolist())}
        return masters, codes, [float(a) for a in z["alphas"].tolist()], anchors, int(z["version"][0])
