#!/usr/bin/env python3
"""Check the TRUNK versions of a run started as RUN_PRODUCTION_SHAPE.md describes, with the independent
checker (scripts/trunk_independent_oracle.py, `verify_fleet_independent`). READ-ONLY for the run.

usage:
  check_run_trunk.py --work-dir WORK --learner-work DIR [--learner-work DIR ...] --root-pub PIN --out REPORT.json
                     [--fragments 0,1,5-7] [--max-versions N] [--offer-store DIR] [--scratch DIR]
                     [--relay-dir DIR ...] [--grants-from-control-store]

What it reads (every file opened for reading only; nothing under WORK or a learner directory is created,
written, renamed or locked):

  * WORK/run/run-object.cbor, verified under the pinned root key: `legacy_trunk_home`, `update_guards`;
  * WORK/trunk_genesis (manifest.json, pub_NNN.bf16): its identity must be the sealed `genesis_sha256`;
  * every relay store WORK/volumes/*/backbone.sqlite (+ its write-ahead file) and
    backbone.trunk_proofs.sqlite: COPIED to the scratch directory and read there. A read-only SQLite
    connection to a store in write-ahead mode still opens the store's shared-memory file for writing and
    takes locks in it, so the live files are never opened by SQLite here. The copy is taken again when the
    store's main file or the head of its write-ahead file changed while it was copied;
  * the relays' blob directories WORK/volumes/*/blobs: offer packets, published update blobs, absolutes;
  * each learner's WORK_L/volume/trunk_install_journal.jsonl (and its rotated `.1`).

What a run keeps, and for how long (the reason for --offer-store): the relays keep version RECORDS and the
homes' proofs for good; they keep a learner's OFFER (envelope, node-auth header, packets) only until the
home's next replicated checkpoint of the fragment, and a published update BLOB only for the newest
`keep_blobs` versions. A replay starts at genesis and needs every accepted offer since. `--offer-store DIR`
(outside the run) makes this command copy every offer and blob it can still read into DIR and read from DIR
what the relays have dropped; run it during the run more often than the homes checkpoint and the store
holds every offer. Each copied packet and blob is stored under its content id and re-hashed when read; an
offer is accepted by the checker only with its learner's signature.

Grant records. A run that seals `update_guards.enforce_grant_scope` is judged by the checker only with the
data authority's completed-grant records, which are in the control store and in no file of the run.
`--grants-from-control-store` reads them there (one range read with the operator's client certificate under
WORK/pki; nothing is written to the store) and, with --offer-store, keeps a copy in DIR for runs of this
command after the control store has stopped. Without them the checker's own verdict is "not judged"
(a `guard_not_modelled` divergence) and this command reports the run as not exact.

What is given to the checker: per fragment the longest prefix of committed versions for which every
accepted offer can still be read, cut further so that no record names (in the ledger frontier it carries)
a record that is not given. Records after that prefix are checked here for what signed records alone show
(both home signatures, the chain, the relays agreeing, blob and absolute digests, learner journals) and each
is listed as NOT_CHECKED for the replay.

Output: `NOT_CHECKED <what>: <why>` for every comparison that could not be made, then
`CHECK_TRUNK exact=<bool> versions=<n> fragments=<k of n> accepted_offers=<n> divergences=<n>`, then the
first divergences. versions: records whose signatures and chain were checked; fragments: k fragments whose
EVERY collected version was replayed bit for bit, of n in the genesis; accepted_offers: accepted offers of
the versions given to the replay.

Exit: 0 exact, something replayed, and every selected fragment with versions replayed over all of them;
1 a divergence; 2 refused (bad arguments, an output path inside the run, an unverifiable run object);
3 no divergence but a selected fragment was not replayed over all its versions, or nothing was replayed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import sqlite3
import sys
import tempfile
import time
import urllib.parse
from collections.abc import Mapping as _MappingABC
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ACCEPTED = "accepted"
UPTO = "guard.upto."
_CHUNK = 8 << 20


class Refused(Exception):
    pass


# ---------------------------------------------------------------------------------------------
# reading without writing
# ---------------------------------------------------------------------------------------------
def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _read(path: Path) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


def _copy_out(src: Path, dst: Path) -> None:
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout, _CHUNK)


def _wal_head(wal: Path) -> bytes | None:
    try:
        with open(wal, "rb") as fh:
            return fh.read(32)
    except FileNotFoundError:
        return None


def snapshot_sqlite(src: Path, dst: Path, tries: int = 8) -> bool:
    """Copy a SQLite store and its write-ahead file out of the run; True when a stable copy was taken.

    Stable: the main file's size and modification time and the first 32 bytes of the write-ahead file
    (its salts change when it is restarted after a checkpoint) are the same before and after the copy.
    Frames appended to the write-ahead file meanwhile are a longer or shorter prefix; SQLite ignores a
    torn last frame by its checksum."""
    wal_src, wal_dst = Path(str(src) + "-wal"), Path(str(dst) + "-wal")
    for _ in range(tries):
        try:
            st0 = src.stat()
        except FileNotFoundError:
            return False
        head0 = _wal_head(wal_src)
        _copy_out(src, dst)
        for stale in (wal_dst, Path(str(dst) + "-shm")):
            if stale.exists():
                stale.unlink()
        if head0 is not None:
            try:
                _copy_out(wal_src, wal_dst)
            except FileNotFoundError:
                pass
        try:
            st1 = src.stat()
        except FileNotFoundError:
            return False
        if (st0.st_size, st0.st_mtime_ns) == (st1.st_size, st1.st_mtime_ns) and head0 == _wal_head(wal_src):
            return True
        time.sleep(0.25)
    raise Refused(f"no stable copy of {src} in {tries} tries (the store is checkpointing all the time)")


def open_copy(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{urllib.parse.quote(str(path))}?mode=ro", uri=True)


def blob_relpath(cid: str) -> str:
    digest = str(cid).split(":", 1)[-1]
    return os.path.join(digest[:2], digest[2:4], digest)


def cid_of_file(path: Path) -> str:
    h = hashlib.blake2b(digest_size=32)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return "b2:" + h.hexdigest()


# ---------------------------------------------------------------------------------------------
# what the checker is handed: records as the relays serve them, offers and blobs read on demand
# ---------------------------------------------------------------------------------------------
class ServedRecord:
    """A version record with the attributes the checker reads and, as `to_dict()`, exactly the JSON
    object a relay stores and serves (the form the home's whole-record signature covers)."""

    __slots__ = ("_plain", "_rec")

    def __init__(self, plain: Mapping[str, Any]) -> None:
        from mesh.runtime.trunk_syncer.wire import VersionRecord

        self._plain = dict(plain)
        # the wire type compares a record's `home_map_digest` with a map in the process environment; this
        # command has none and compares the field with the SEALED map itself (see `run_check`)
        self._rec = VersionRecord.from_dict({k: v for k, v in self._plain.items() if k != "home_map_digest"})

    def __getattr__(self, name: str) -> Any:
        return getattr(self._rec, name)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._plain))


class LazyBlob:
    """A blob on disk: bytes are read when asked for and not kept."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __bytes__(self) -> bytes:
        return _read(self.path)

    def __len__(self) -> int:
        return self.path.stat().st_size

    def __getitem__(self, key: Any) -> bytes:
        if isinstance(key, slice) and key.step in (None, 1) and (key.start or 0) >= 0 and key.stop is not None and key.stop >= 0:
            with open(self.path, "rb") as fh:
                fh.seek(key.start or 0)
                return fh.read(key.stop - (key.start or 0))
        return _read(self.path)[key]


class LazyBlobs(_MappingABC):
    def __init__(self, paths: Mapping[tuple[int, int], Path]) -> None:
        self._paths = dict(paths)

    def __getitem__(self, key: tuple[int, int]) -> LazyBlob:
        return LazyBlob(self._paths[key])

    def __iter__(self):
        return iter(self._paths)

    def __len__(self) -> int:
        return len(self._paths)


class Lane(_MappingABC):
    """One lane of a retained offer; `fresh` and `debt` are read from disk at each access."""

    _KEYS = ("fresh", "debt", "g_norm", "e_norm", "fresh_cid", "debt_cid")

    def __init__(self, lane: Mapping[str, Any], fresh: Path | None, debt: Path | None) -> None:
        self._lane, self._fresh, self._debt = lane, fresh, debt

    def __getitem__(self, key: str) -> Any:
        if key == "fresh":
            return _read(self._fresh) if self._fresh is not None else b""
        if key == "debt":
            return _read(self._debt) if self._debt is not None else b""
        if key in ("g_norm", "e_norm"):
            return float(self._lane[key])
        if key in ("fresh_cid", "debt_cid"):
            return str(self._lane.get(key, "") or "")
        raise KeyError(key)

    def __iter__(self):
        return iter(self._KEYS)

    def __len__(self) -> int:
        return len(self._KEYS)


def offer_for_checker(env: Mapping[str, Any], packet_paths: Mapping[str, Path]) -> dict[str, Any]:
    """`retained_offers[offer_id]`: the offer as a relay holds it (the envelope row and its packets)."""
    plain = {k: v for k, v in env.items() if k != "_learner_auth"}
    lanes = {}
    for lane in env.get("lanes") or ():
        f_cid, d_cid = str(lane.get("fresh_cid", "") or ""), str(lane.get("debt_cid", "") or "")
        lanes[str(lane["cls"])] = Lane(lane, packet_paths.get(f_cid) if f_cid else None, packet_paths.get(d_cid) if d_cid else None)
    out: dict[str, Any] = {
        "node_id": int(env["node_id"]), "c_tokens": int(env["c_tokens"]), "c_steps": int(env["c_steps"]),
        "density": float(env.get("density", 0.0) or 0.0), "is_owner": False,
        "grant_ids": tuple(str(g) for g in (env.get("grant_ids") or ())), "lanes": lanes, "envelope": plain,
    }
    raw_auth = (env.get("_learner_auth") or {}).get("x-mesh-trunk-node-auth") if isinstance(env.get("_learner_auth"), Mapping) else None
    if raw_auth:
        try:
            out["auth"] = json.loads(raw_auth) if isinstance(raw_auth, str) else dict(raw_auth)
        except (TypeError, ValueError):
            pass
    return out


# ---------------------------------------------------------------------------------------------
# the offer store (outside the run): what the relays drop
# ---------------------------------------------------------------------------------------------
class OfferStore:
    """DIR/offers/f<fragment>/<offer id>.json (the relay's envelope row), DIR/packets/.. and
    DIR/published/.. (bytes under their content id). Nothing here is trusted: a packet or blob is used
    only when it hashes to the id the signed envelope or record names."""

    def __init__(self, root: Path | None) -> None:
        self.root = root
        if root is not None:
            for sub in ("offers", "packets", "published"):
                (root / sub).mkdir(parents=True, exist_ok=True)
        self.added = {"offers": 0, "packets": 0, "published": 0}

    def _put(self, sub: str, cid: str, src: Path) -> None:
        assert self.root is not None
        dst = self.root / sub / blob_relpath(cid)
        if dst.exists():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
        try:
            _copy_out(src, tmp)
        except FileNotFoundError:
            return
        if cid_of_file(tmp) != cid:
            tmp.unlink()
            return
        os.replace(tmp, dst)
        self.added[sub] += 1

    def put_packet(self, cid: str, src: Path) -> None:
        if self.root is not None:
            self._put("packets", cid, src)

    def put_published(self, cid: str, src: Path) -> None:
        if self.root is not None:
            self._put("published", cid, src)

    def put_offer(self, fid: int, offer_id: str, row: Mapping[str, Any]) -> None:
        if self.root is None:
            return
        safe = "".join(c for c in str(offer_id) if c.isalnum() or c in "-_.")[:160]
        dst = self.root / "offers" / f"f{int(fid)}" / f"{safe}.json"
        if dst.exists():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(row, sort_keys=True), encoding="utf-8")
        os.replace(tmp, dst)
        self.added["offers"] += 1

    def offers(self, fragments: Iterable[int] | None = None) -> Iterable[dict[str, Any]]:
        if self.root is None:
            return
        for d in sorted((self.root / "offers").glob("f*")):
            try:
                fid = int(d.name[1:])
            except ValueError:
                continue
            if fragments is not None and fid not in fragments:
                continue
            for p in sorted(d.glob("*.json")):
                try:
                    yield json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue

    def path(self, sub: str, cid: str) -> Path | None:
        if self.root is None:
            return None
        p = self.root / sub / blob_relpath(cid)
        return p if p.is_file() else None

    def load_grants(self) -> dict[str, dict[str, Any]] | None:
        if self.root is None or not (self.root / "completed_grants.json").is_file():
            return None
        return json.loads((self.root / "completed_grants.json").read_text(encoding="utf-8"))

    def save_grants(self, grants: Mapping[str, Mapping[str, Any]]) -> None:
        if self.root is None:
            return
        tmp = self.root / f"completed_grants.json.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(grants, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.root / "completed_grants.json")

    def verified_state_paths(self, fid: int) -> tuple[Path, Path] | None:
        if self.root is None:
            return None
        d = self.root / "verified_state"
        return d / f"f{int(fid)}.json", d / f"f{int(fid)}.npz"

    def load_verified_state(self, fid: int, *, run_id: str, genesis_identity: str) -> tuple[dict[str, Any] | None, str | None]:
        """Load and SHA-256-verify persisted fragment resume state.
        Returns ``(state, None)`` when present & valid, ``(None, None)`` when absent,
        or ``(None, error_detail)`` when tampered or corrupt."""
        paths = self.verified_state_paths(fid)
        if paths is None:
            return None, None
        meta_p, npz_p = paths
        if not meta_p.exists() and not npz_p.exists():
            return None, None
        if not meta_p.is_file() or not npz_p.is_file():
            return None, "verified_state pair incomplete (missing .json or .npz)"
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            return None, f"unreadable verified_state metadata: {type(exc).__name__}: {exc}"
        if (
            str(meta.get("run_id") or "") != str(run_id)
            or str(meta.get("genesis_identity") or "") != str(genesis_identity)
            or int(meta.get("fragment_id", -1)) != int(fid)
        ):
            return None, "verified_state binding mismatch (run_id, genesis_identity, or fragment_id)"
        want_sha = str(meta.get("npz_sha256") or "")
        try:
            raw_npz = npz_p.read_bytes()
        except OSError as exc:
            return None, f"cannot read verified_state npz: {exc}"
        got_sha = hashlib.sha256(raw_npz).hexdigest()
        if not want_sha or got_sha != want_sha:
            return None, f"verified_state npz sha256 mismatch: {got_sha} != {want_sha}"
        try:
            import io
            import numpy as np

            with np.load(io.BytesIO(raw_npz), allow_pickle=False) as z:
                pub_raw = bytes(z["pub_raw"].tobytes())
                residual = np.array(z["residual"], dtype=np.float32, copy=True)
                u_map: dict[str, Any] = {}
                router_carry = None
                for k in z.files:
                    if k.startswith("u__"):
                        u_map[k[3:]] = np.array(z[k], dtype=np.float32, copy=True)
                    elif k == "router_carry":
                        router_carry = np.array(z[k], dtype=np.float32, copy=True)
        except Exception as exc:  # noqa: BLE001
            return None, f"corrupt verified_state npz payload: {type(exc).__name__}: {exc}"
        return {
            "version": int(meta["version"]),
            "digest": str(meta["digest"]),
            "pub_raw": pub_raw,
            "residual": residual,
            "u": u_map,
            "cls_meta": meta.get("cls_meta") or {},
            "guard_baselines": meta.get("guard_baselines") or {},
            "guard_dup_history": meta.get("guard_dup_history") or {},
            "merged_debt_offers": meta.get("merged_debt_offers") or [],
            **({"router_carry": router_carry} if router_carry is not None else {}),
        }, None

    def save_verified_state(
        self, fid: int, *, run_id: str, genesis_identity: str, state: Mapping[str, Any]
    ) -> None:
        if self.root is None:
            return
        import io
        import numpy as np

        paths = self.verified_state_paths(fid)
        assert paths is not None
        meta_p, npz_p = paths
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            "pub_raw": np.frombuffer(bytes(state["pub_raw"]), dtype=np.uint8),
            "residual": np.asarray(state["residual"], dtype=np.float32),
        }
        for cls_name, arr in (state.get("u") or {}).items():
            arrays[f"u__{cls_name}"] = np.asarray(arr, dtype=np.float32)
        if state.get("router_carry") is not None:
            arrays["router_carry"] = np.asarray(state["router_carry"], dtype=np.float32)
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        raw_npz = buf.getvalue()
        npz_sha = hashlib.sha256(raw_npz).hexdigest()
        tmp_npz = npz_p.with_name(npz_p.name + f".{os.getpid()}.tmp")
        tmp_npz.write_bytes(raw_npz)
        os.replace(tmp_npz, npz_p)
        meta = {
            "v": 1,
            "run_id": str(run_id),
            "genesis_identity": str(genesis_identity),
            "fragment_id": int(fid),
            "version": int(state["version"]),
            "digest": str(state["digest"]),
            "npz_sha256": npz_sha,
            "cls_meta": state.get("cls_meta") or {},
            "guard_baselines": state.get("guard_baselines") or {},
            "guard_dup_history": state.get("guard_dup_history") or {},
            "merged_debt_offers": list(state.get("merged_debt_offers") or ()),
        }
        tmp_meta = meta_p.with_name(meta_p.name + f".{os.getpid()}.tmp")
        tmp_meta.write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
        os.replace(tmp_meta, meta_p)

    def remove_file(self, path: Path) -> int:
        try:
            sz = path.stat().st_size
            path.unlink()
            return int(sz)
        except OSError:
            return 0


# ---------------------------------------------------------------------------------------------
# collection
# ---------------------------------------------------------------------------------------------
def parse_fragments(text: str | None) -> list[int] | None:
    if not text:
        return None
    out: set[int] = set()
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def sealed_run_object(work: Path, root_pub: Path) -> dict[str, Any]:
    from mesh.control import production_policy as PP

    try:
        return PP.verify_and_enforce_run_object_file(
            work / "run" / "run-object.cbor", root_pub_path=root_pub, work_dir=work, env={}, where="check-run-trunk")
    except SystemExit as exc:  # the policy module's own refusal
        raise Refused(f"run object not verified under the pinned root key: {exc}") from None
    except Exception as exc:  # noqa: BLE001
        raise Refused(f"run object not verified under the pinned root key: {type(exc).__name__}: {exc}") from None


def read_journal(lw: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A learner's install journal, oldest first (the rotated file, then the live one). A last line
    without its newline is a write in progress and is left out."""
    rows: list[dict[str, Any]] = []
    note = {"dir": str(lw), "files": [], "entries": 0, "unreadable_lines": 0}
    base = lw / "volume" / "trunk_install_journal.jsonl"
    for p in (base.with_name(base.name + ".1"), base):
        if not p.is_file():
            continue
        raw = _read(p)
        note["files"].append({"path": str(p), "bytes": len(raw)})
        if raw and not raw.endswith(b"\n"):
            raw = raw[: raw.rfind(b"\n") + 1]
        for line in raw.splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                rows.append({"fragment_id": int(d["fragment_id"]), "version": int(d["version"]), "digest": str(d["digest"]),
                             "kind": str(d.get("kind", "")), "learner": lw.name})
            except (ValueError, KeyError, TypeError):
                note["unreadable_lines"] += 1
    note["entries"] = len(rows)
    return rows, note


def collect_relays(relay_dirs: Sequence[Path], run_id: str, scratch: Path, max_versions: int | None) -> dict[str, Any]:
    """Committed records, proofs, envelope rows, absolutes of every relay, from copies of their stores."""
    rec_text: dict[tuple[int, int], dict[str, list[str]]] = {}      # (f, v) -> record json text -> relays
    meta: dict[tuple[int, int], dict[str, Any]] = {}
    proofs: dict[tuple[int, int], list[dict[str, Any]]] = {}
    envelopes: dict[str, dict[str, Any]] = {}
    absolutes: list[dict[str, Any]] = []
    relays: list[dict[str, Any]] = []
    for i, rd in enumerate(relay_dirs):
        note: dict[str, Any] = {"dir": str(rd), "records": 0, "uncommitted_rows": 0, "proofs": 0, "envelopes": 0}
        dst = scratch / f"relay_{i}"
        dst.mkdir(parents=True, exist_ok=True)
        if not snapshot_sqlite(rd / "backbone.sqlite", dst / "backbone.sqlite"):
            note["error"] = "no backbone.sqlite"
            relays.append(note)
            continue
        # the proofs after the records: a home's proof is stored before its record is committed
        have_proofs = snapshot_sqlite(rd / "backbone.trunk_proofs.sqlite", dst / "backbone.trunk_proofs.sqlite")
        db = open_copy(dst / "backbone.sqlite")
        try:
            lim = "" if max_versions is None else f" AND version<={int(max_versions)}"
            for f, v, committed, blob_cid, retained, text in db.execute(
                    "SELECT fragment_id, version, committed, blob_cid, blob_retained, record_json FROM trunk_versions "
                    f"WHERE run_id=?{lim} ORDER BY fragment_id, version", (run_id,)):
                if not int(committed):
                    note["uncommitted_rows"] += 1
                    continue
                note["records"] += 1
                rec_text.setdefault((int(f), int(v)), {}).setdefault(str(text), []).append(rd.name)
                m = meta.setdefault((int(f), int(v)), {"blob_cid": str(blob_cid or ""), "blob_at": []})
                if int(retained) and blob_cid:
                    m["blob_at"].append(rd)
            for f, _seq, v, oid, env_json, packets_json in db.execute(
                    "SELECT fragment_id, seq, version, offer_id, envelope_json, packets_json FROM trunk_envelopes WHERE run_id=?", (run_id,)):
                note["envelopes"] += 1
                envelopes.setdefault(str(oid), {"fragment_id": int(f), "version": int(v), "offer_id": str(oid),
                                                "envelope_json": str(env_json), "packets_json": str(packets_json), "relay": str(rd)})
            # offers a checkpoint has covered and the relay still holds for this copy (sealed
            # legacy_trunk_home.relay_offer_hold_s; the table exists only on a relay of such a run)
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trunk_env_held'").fetchone():
                note["held_envelopes"] = 0
                for f, _seq, v, oid, env_json, packets_json in db.execute(
                        "SELECT fragment_id, seq, version, offer_id, envelope_json, packets_json FROM trunk_env_held WHERE run_id=?", (run_id,)):
                    note["held_envelopes"] += 1
                    envelopes.setdefault(str(oid), {"fragment_id": int(f), "version": int(v), "offer_id": str(oid),
                                                    "envelope_json": str(env_json), "packets_json": str(packets_json), "relay": str(rd)})
            for f, v, digest, cid, nbytes in db.execute(
                    "SELECT fragment_id, version, digest, cid, nbytes FROM trunk_absolutes WHERE run_id=?", (run_id,)):
                absolutes.append({"fragment_id": int(f), "version": int(v), "digest": str(digest), "cid": str(cid),
                                  "nbytes": int(nbytes), "relay": str(rd)})
        finally:
            db.close()
        if have_proofs:
            pdb = open_copy(dst / "backbone.trunk_proofs.sqlite")
            try:
                for f, v, pj in pdb.execute("SELECT fragment_id, version, proof_json FROM trunk_record_proofs WHERE run_id=?", (run_id,)):
                    try:
                        proof = json.loads(pj)
                    except ValueError:
                        continue
                    note["proofs"] += 1
                    rows = proofs.setdefault((int(f), int(v)), [])
                    if proof not in rows:
                        rows.append(proof)
            finally:
                pdb.close()
        relays.append(note)
        shutil.rmtree(dst, ignore_errors=True)
    return {"rec_text": rec_text, "meta": meta, "proofs": proofs, "envelopes": envelopes, "absolutes": absolutes, "relays": relays}


def grants_from_control_store(work: Path, run_id: str) -> dict[str, dict[str, Any]]:
    """The data authority's durable completed-grant records, read at one revision from the run's control
    store with the operator's own client certificate (a range read; nothing is written)."""
    from mesh.control.client import EtcdControlStore
    from mesh.data import grants as DG
    from mesh.runtime.backbone import tls as BT

    info = json.loads(_read(work / "etcd_info.json"))
    endpoints = [str(e) for e in info["endpoints"]]
    if endpoints and all(e.startswith("http://") for e in endpoints):
        # a proof kit whose control store was started without the run's certificates (never a production
        # run: its voters are started with mutual TLS and `prodshape_ctl.py wait etcd` refuses a plaintext one)
        store = EtcdControlStore(endpoints, timeout=10.0)
    else:
        prep = json.loads(_read(work / "prep_info.json"))
        pki = prep.get("pki") or prep
        cc = pki["control_client"]
        ctx = BT.make_etcd_ssl_context(ca_path=str(pki.get("ca_cert_path") or pki["ca"]["cert_path"]),
                                       cert_path=str(cc["cert_path"]), key_path=str(cc["key_path"]))
        store = EtcdControlStore(endpoints, timeout=10.0, ssl_context=ctx)
    out: dict[str, dict[str, Any]] = {}
    for rec in DG.read_completed_grant_records(store, run_id):
        out[str(rec["range_id"])] = {"participant_id": str(rec["participant_id"]), "completed": int(rec["tokens"]) > 0,
                                     "completed_tokens": int(rec["tokens"]), "completion_order": int(rec.get("completed_unix_ms", 0))}
    return out


# ---------------------------------------------------------------------------------------------
# the check
# ---------------------------------------------------------------------------------------------
def run_check(**kw: Any) -> dict[str, Any]:
    """`_run_check` with a scratch directory of its own (removed afterwards) when none is given."""
    if kw.get("scratch") is not None:
        return _run_check(**kw)
    tmp = Path(tempfile.mkdtemp(prefix="check_run_trunk_"))
    try:
        return _run_check(**dict(kw, scratch=tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_check(*, work: Path, learner_works: Sequence[Path], root_pub: Path, scratch: Path, fragments: Sequence[int] | None = None,
               max_versions: int | None = None, offer_store: Path | None = None,
               relay_dirs: Sequence[Path] | None = None, genesis_dir: Path | None = None,
               grants_from_store: bool = False, prune_verified: bool = False, max_divergences: int = 200) -> dict[str, Any]:
    t_start = time.time()
    work = work.resolve()
    run_roots = [work] + [Path(p).resolve() for p in learner_works]
    for what, p in (("--offer-store", offer_store), ("--scratch", scratch)):
        if p is not None and any(_inside(Path(p), r) for r in run_roots):
            raise Refused(f"{what} {p} is inside the run: this command writes nothing there")
    scratch = Path(scratch)
    if any(_inside(scratch, r) for r in run_roots):
        raise Refused(f"the scratch directory {scratch} is inside the run: pass --scratch")
    scratch.mkdir(parents=True, exist_ok=True)

    from mesh.participant.backends.synthetic.layout import fragment_digest_from_raw_bytes, load_layouts_from_genesis
    from mesh.runtime.export_init import genesis_identity_sha256
    from scripts import trunk_independent_oracle as KIT

    not_checked: list[dict[str, str]] = []
    own_div: list[dict[str, Any]] = []

    def nc(what: str, why: str) -> None:
        not_checked.append({"what": what, "why": why})

    def div(kind: str, fid: int, version: int, expected: str, actual: str, detail: str = "") -> None:
        own_div.append({"source": "signed_records", "kind": kind, "fragment_id": int(fid), "version": int(version),
                        "expected": str(expected), "actual": str(actual), "offer_id": "", "node_id": 0, "detail": detail})

    # ---- sealed run object and genesis ----
    ro = sealed_run_object(work, root_pub)
    lth = dict(ro.get("legacy_trunk_home") or {})
    if not lth:
        raise Refused("the run object seals no legacy_trunk_home: this run has no trunk homes")
    run_id = str(lth.get("run_id") or ro.get("run_id") or "")
    guards = ro.get("update_guards")
    gdir = Path(genesis_dir) if genesis_dir is not None else work / "trunk_genesis"
    layouts, genesis_digests, manifest = load_layouts_from_genesis(gdir)
    identity = genesis_identity_sha256(manifest)
    sealed_identity = str(lth.get("genesis_sha256", "") or "")
    if not sealed_identity:
        nc("genesis identity", "the run object seals no legacy_trunk_home.genesis_sha256")
    elif identity != sealed_identity:
        div("genesis_identity_mismatch", -1, 0, sealed_identity, identity,
            f"{gdir}/manifest.json is not the genesis the run sealed")
    home_pubkeys = {str(k): (bytes.fromhex(v) if isinstance(v, str) else bytes(v)) for k, v in (lth.get("home_pubkeys") or {}).items()}
    all_fragments = sorted(layouts)
    selected = all_fragments if fragments is None else [f for f in fragments if f in layouts]
    if fragments is not None and len(selected) != len(set(fragments)):
        raise Refused(f"--fragments names fragments the genesis does not have: {sorted(set(fragments) - set(layouts))}")
    selected_set = set(selected)

    # ---- the relays' stores ----
    if relay_dirs is None:
        relay_dirs = sorted(p.parent for p in (work / "volumes").glob("*/backbone.sqlite"))
    if not relay_dirs:
        raise Refused(f"no relay store under {work}/volumes")
    got = collect_relays([Path(p) for p in relay_dirs], run_id, scratch, max_versions)
    blob_roots = [Path(p) / "blobs" for p in relay_dirs]
    store = OfferStore(Path(offer_store) if offer_store is not None else None)

    def find(cid: str, sub: str) -> Path | None:
        # the offer store's own copy first: a relay releases packets and blobs while this command runs, and
        # a file found on a relay may be gone when the checker reads it (the copy is never released)
        kept = store.path(sub, cid)
        if kept is not None:
            return kept
        rel = blob_relpath(cid)
        for root in blob_roots:
            p = root / rel
            if p.is_file():
                return p
        return store.path(sub, cid)

    # ---- records: one text per (fragment, version) on every relay that has it; contiguous from 1 ----
    records: dict[int, list[ServedRecord]] = {f: [] for f in all_fragments}
    for f in all_fragments:
        v = 1
        while (f, v) in got["rec_text"]:
            texts = got["rec_text"][(f, v)]
            if len(texts) > 1:
                div("relay_records_disagree", f, v, "one committed record on every relay",
                    "; ".join(f"{hashlib.sha256(t.encode()).hexdigest()[:12]} on {sorted(r)}" for t, r in texts.items()))
            text = sorted(texts.items(), key=lambda it: (-len(it[1]), it[0]))[0][0]
            try:
                plain = json.loads(text)
                records[f].append(ServedRecord(plain))
            except Exception as exc:  # noqa: BLE001
                div("record_unreadable", f, v, "a version record", f"{type(exc).__name__}: {exc}")
                break
            bound = plain.get("home_map_digest")
            want_map = KIT._sealed_home_map_digest(lth, int(plain.get("run_epoch", 0) or 0))
            if bound is not None and want_map is not None and str(bound) != want_map:
                div("home_map_binding_mismatch", f, v, want_map, str(bound), "the record names another home map than the sealed one")
            v += 1
        later = sorted(vv for (ff, vv) in got["rec_text"] if ff == f and vv >= v)
        if later:
            nc(f"fragment {f} versions {later[0]}..{later[-1]} ({len(later)} records)",
               f"no relay holds a committed record of version {v}: the versions after the gap are not part of a chain from genesis")
    collected = {f: len(records[f]) for f in all_fragments}

    # ---- optional verified resume state (when --prune-verified is set) ----
    resume_states: dict[int, dict[str, Any]] = {}
    resume_v: dict[int, int] = {}
    if prune_verified and store.root is not None:
        for f in all_fragments:
            st_loaded, st_err = store.load_verified_state(f, run_id=run_id, genesis_identity=identity)
            if st_err is not None:
                div("verified_state_tampered", f, 0, "valid sha256-verified resume state", st_err)
            elif st_loaded is not None:
                rv = int(st_loaded["version"])
                if rv > collected[f] or (rv > 0 and str(records[f][rv - 1].digest) != str(st_loaded["digest"])):
                    div(
                        "verified_state_tampered", f, rv,
                        (str(records[f][rv - 1].digest) if 0 < rv <= collected[f] else f"version <= {collected[f]}"),
                        str(st_loaded["digest"]),
                    )
                else:
                    resume_states[f] = st_loaded
                    resume_v[f] = rv

    verified_oids_by_frag: set[tuple[int, str]] = set()
    for f, rv in resume_v.items():
        for rec in records[f][:rv]:
            for c in rec.contributors:
                verified_oids_by_frag.add((f, str(c.offer_id)))
    unverified_oids_by_frag: set[tuple[int, str]] = set()
    for f in all_fragments:
        rv = resume_v.get(f, 0)
        for rec in records[f][rv:]:
            for c in rec.contributors:
                unverified_oids_by_frag.add((f, str(c.offer_id)))

    # ---- offers: the relays' envelope rows, then the offer store ----
    offer_rows: dict[str, dict[str, Any]] = dict(got["envelopes"])
    for oid, row in got["envelopes"].items():
        fid_row = int(row["fragment_id"])
        if prune_verified and (fid_row, oid) in verified_oids_by_frag and (fid_row, oid) not in unverified_oids_by_frag:
            continue
        store.put_offer(fid_row, oid, {k: row[k] for k in ("fragment_id", "version", "offer_id", "envelope_json", "packets_json")})
        # the packets of EVERY offer the relays hold, whatever fragments this call replays: a call for one fragment
        # in turn would otherwise copy a fragment's packets once in as many calls as there are fragments, and the
        # relays release them relay_offer_hold_s after a checkpoint (a hardware run: 24 offers lost in 2.5 hours)
        if store.root is not None:
            for pk in json.loads(row["packets_json"]):
                src = find(str(pk["cid"]), "packets")
                if src is not None and not _inside(src, store.root):
                    store.put_packet(str(pk["cid"]), src)
    for row in store.offers():
        offer_rows.setdefault(str(row["offer_id"]), dict(row, relay="offer store"))

    retained: dict[str, dict[str, Any]] = {}
    offer_gone: dict[str, str] = {}

    def offer_ready(oid: str, fid: int) -> bool:
        if oid in retained:
            return True
        if oid in offer_gone:
            return False
        row = offer_rows.get(oid)
        if row is None:
            offer_gone[oid] = "no relay holds its envelope any more and it is not in the offer store"
            return False
        env = json.loads(row["envelope_json"])
        paths: dict[str, Path] = {}
        if fid in selected_set:           # packets are read for replayed fragments only
            for pk in json.loads(row["packets_json"]):
                p = find(str(pk["cid"]), "packets")
                if p is None:
                    offer_gone[oid] = f"its packet {pk['cid'][:19]} is on no relay any more and not in the offer store"
                    return False
                paths[str(pk["cid"])] = p
        retained[oid] = offer_for_checker(env, paths)
        return True

    # ---- the prefix the checker can be given ----
    cut: dict[int, int] = {}
    why_cut: dict[int, str] = {}
    for f in all_fragments:
        k = 0
        rv = resume_v.get(f, 0)
        for rec in records[f]:
            if int(rec.version) <= rv:
                k = int(rec.version)
                continue
            missing = [str(c.offer_id) for c in rec.contributors if c.disposition == ACCEPTED and not offer_ready(str(c.offer_id), f)]
            if missing:
                why_cut[f] = (f"version {int(rec.version)} accepted offer {missing[0]}: {offer_gone[missing[0]]}"
                              + (f" ({len(missing)} offers of this version)" if len(missing) > 1 else ""))
                break
            k = int(rec.version)
        cut[f] = k
    changed = True
    while changed:                        # no record given may name, in its frontier, a record not given
        changed = False
        for f in all_fragments:
            for rec in records[f][: cut[f]]:
                st = rec.stats if isinstance(rec.stats, _MappingABC) else {}
                for key, val in st.items():
                    if not str(key).startswith(UPTO):
                        continue
                    try:
                        g, u = int(str(key)[len(UPTO):]), int(val)
                    except ValueError:
                        continue
                    if g != f and u > cut.get(g, 0):
                        cut[f] = int(rec.version) - 1
                        why_cut[f] = (f"version {int(rec.version)} names fragment {g} version {u} in the ledger frontier it read, "
                                      f"and fragment {g} can be given to the checker only up to version {cut.get(g, 0)}"
                                      + (f" ({why_cut[g]})" if g in why_cut else
                                         " (--max-versions)" if max_versions is not None and cut.get(g, 0) == max_versions else ""))
                        changed = True
                        break
                if cut[f] < int(rec.version):
                    break
    # ---- the offers a record REFUSED, inside the prefix: the checker recomputes a refusal decided on the
    # offer's own numbers from the offer's bytes, and finds the cause of a retry refusal in the envelope (its
    # base version, the grants it cites). They were never asked for: a refused offer whose envelope and
    # packets stood in a relay's table or in the offer store reached the checker as "absent", and every such
    # refusal was reported as not checkable. A refused offer that is really gone does not shorten the prefix.
    refused_offers = {"given": 0, "gone": 0}
    for f in all_fragments:
        rv = resume_v.get(f, 0)
        for rec in records[f][rv: cut[f]]:
            for c in rec.contributors:
                if c.disposition == ACCEPTED:
                    continue
                refused_offers["given" if offer_ready(str(c.offer_id), f) else "gone"] += 1
    if refused_offers["gone"]:
        nc(f"{refused_offers['gone']} refused offers of the replayed versions",
           "no relay holds their envelope or a packet any more and they are not in the offer store (a relay keeps "
           "a refused offer as long as an accepted one: to the next checkpoint of its fragment, and for the sealed "
           "relay_offer_hold_s after it); the checker reports each as a refusal it cannot recompute")
    for f in all_fragments:
        if cut[f] < collected[f]:
            nc(f"replay of fragment {f} versions {cut[f] + 1}..{collected[f]}",
               why_cut.get(f, "not given to the checker") + "; the replay starts at genesis and needs every accepted offer since")
        if f not in selected_set and collected[f]:
            nc(f"replay of fragment {f} ({collected[f]} versions)", "left out by --fragments")

    # ---- what signed records alone show, over every collected record ----
    sig_ok = {"first": 0, "whole": 0}
    proof_for_kit: dict[str, dict[str, Any]] = {}
    for f in all_fragments:
        prev = str(genesis_digests[f])
        for rec in records[f]:
            v = int(rec.version)
            if str(rec.prev_digest) != prev:
                div("prev_digest_chain_break", f, v, prev, str(rec.prev_digest))
            prev = str(rec.digest)
            rows = got["proofs"].get((f, v)) or []
            same_term = [p for p in rows if str(p.get("term")) == str(int(rec.term))]
            if not same_term:
                div("missing_home_signature", f, v, f"a home proof for term {int(rec.term)}",
                    "absent" if not rows else f"proofs of terms {sorted(str(p.get('term')) for p in rows)} only")
                continue
            good = None
            why = ""
            for proof in same_term:
                ok1, why1 = KIT._verify_home_record_proof(
                    run_id=run_id, run_epoch=int(rec.run_epoch), fragment_id=f, version=v, prev_digest=str(rec.prev_digest),
                    digest=str(rec.digest), blob_cid=str(rec.blob_cid), kind=str(rec.kind), proof=proof, home_pubkeys=home_pubkeys)
                ok2, why2 = KIT._verify_home_whole_record_proof(run_id=run_id, record=rec.to_dict(), proof=proof, home_pubkeys=home_pubkeys)
                if ok1 and ok2:
                    good = proof
                    break
                why = why1 or why2
            if good is None:
                div("invalid_home_signature", f, v, "both home signatures over the record as the relays hold it", why)
                good = same_term[0]
            else:
                sig_ok["first"] += 1
                sig_ok["whole"] += 1
            proof_for_kit[f"{f}:{v}"] = good

    # published update blobs and absolutes of the selected fragments: the bytes under the id a record names
    published: dict[tuple[int, int], Path] = {}
    blobs = {"published_checked": 0, "published_not_held": 0, "absolutes_checked": 0, "absolutes_not_checked": 0}
    for f in selected:
        rv = resume_v.get(f, 0)
        for rec in records[f]:
            v = int(rec.version)
            if v <= rv:
                continue
            if str(rec.kind) != "UPDATE" or not str(rec.blob_cid):
                continue
            p = find(str(rec.blob_cid), "published")
            if p is None:
                blobs["published_not_held"] += 1
                continue
            # A relay releases a blob while this command runs (the newest keep_blobs versions are kept; a
            # mirror under relay_mirror_evict releases too): a file that was there when it was found may be
            # gone when it is read. With an offer store the bytes are copied there first and read from the
            # copy; a file that is gone before the copy is "not held", never a failure of the command.
            try:
                if store.root is not None and not _inside(p, store.root):
                    store.put_published(str(rec.blob_cid), p)
                    kept = store.root / "published" / blob_relpath(str(rec.blob_cid))
                    if kept.is_file():
                        p = kept
                actual = cid_of_file(p)
            except FileNotFoundError:
                blobs["published_not_held"] += 1
                continue
            if actual != str(rec.blob_cid):
                div("published_blob_cid_mismatch", f, v, str(rec.blob_cid), actual, f"the blob at {p}")
                continue
            blobs["published_checked"] += 1
            if v <= cut[f]:
                published[(f, v)] = p
    if blobs["published_not_held"]:
        nc(f"published update blobs of {blobs['published_not_held']} versions",
           f"the relays keep the blobs of the newest {lth.get('keep_blobs', 8)} versions of a fragment (sealed keep_blobs) and they are not in the "
           "offer store; the versions themselves are replayed from the offers, only the served bytes are not compared")
    seen_abs: set[tuple[int, int, str]] = set()
    for row in got["absolutes"]:
        f, v = int(row["fragment_id"]), int(row["version"])
        if f not in selected_set or (f, v, row["cid"]) in seen_abs:
            continue
        seen_abs.add((f, v, row["cid"]))
        want = str(genesis_digests[f]) if v == 0 else (str(records[f][v - 1].digest) if v <= collected[f] else None)
        if want is None:
            continue                       # newer than the records collected
        if row["digest"] != want:
            div("absolute_digest_mismatch", f, v, want, row["digest"], f"the relay {row['relay']} names another state as version {v}")
            continue
        p = find(row["cid"], "published")
        lay = layouts[f]
        if p is None or lay.is_router_fragment or p.stat().st_size != int(lay.numel) * 2:
            blobs["absolutes_not_checked"] += 1
            continue
        got_digest = fragment_digest_from_raw_bytes(lay, _read(p))
        if got_digest != want:
            div("absolute_bytes_digest_mismatch", f, v, want, got_digest, f"the absolute at {p}")
        else:
            blobs["absolutes_checked"] += 1
    if blobs["absolutes_not_checked"]:
        nc(f"bytes of {blobs['absolutes_not_checked']} absolutes",
           "not 16-bit values of the fragment's length (a router fragment, or a state stored in another form), or the bytes are gone")

    # learner install journals against every collected record
    journal_rows: list[dict[str, Any]] = []
    journal_notes = []
    j_stats = {"compared": 0, "newer_than_the_records": 0}
    for lw in learner_works:
        rows, note = read_journal(Path(lw))
        journal_notes.append(note)
        if not note["files"]:
            nc(f"install journal of {lw}", "no volume/trunk_install_journal.jsonl there")
        for e in rows:
            f, v = int(e["fragment_id"]), int(e["version"])
            if f not in layouts:
                div("unknown_installed_fragment", f, v, "a fragment of the genesis", f"journal of {e['learner']}")
                continue
            if v > collected[f]:
                j_stats["newer_than_the_records"] += 1      # installed after the stores were copied
                continue
            want = str(genesis_digests[f]) if v == 0 else str(records[f][v - 1].digest)
            j_stats["compared"] += 1
            if e["digest"] != want:
                div("learner_digest_mismatch", f, v, want, e["digest"], f"journal of {e['learner']}")
            if v <= cut[f]:
                journal_rows.append(e)
    nc("learners' signed version receipts",
       "the native learner keeps none: the transport writes its receipt log only when a driver turns it on "
       "(`log_receipts_to`), which the simulated learner and a proof driver do and `learner_join.py` does not")
    nc("offers a relay acknowledged that are in no record",
       "the native learner keeps no log of acknowledged offers; only offers a record names are judged")

    # ---- grants (sealed enforce_grant_scope) ----
    grant_records = None
    grant_identities: dict[int, str] = {}
    grants_note: dict[str, Any] = {"sealed_enforce_grant_scope": bool(isinstance(guards, _MappingABC) and guards.get("enabled") and guards.get("enforce_grant_scope"))}
    if grants_note["sealed_enforce_grant_scope"]:
        kept_grants = store.load_grants()
        if grants_from_store:
            try:
                live = grants_from_control_store(work, run_id)
                grants_note["read_from_control_store"] = len(live)
                kept_grants = dict(kept_grants or {}, **live)
                store.save_grants(kept_grants)
            except Exception as exc:  # noqa: BLE001
                grants_note["error"] = f"{type(exc).__name__}: {exc}"
        if kept_grants is not None:
            # the control store's own records, or the copy an earlier run of this command with
            # --grants-from-control-store left in the offer store (a grant completed since is absent
            # from the copy, and the checker then reports the offer that cites it)
            grant_records = kept_grants
            grants_note["records_given"] = len(kept_grants)
            grants_note["source"] = ("control store" if "read_from_control_store" in grants_note else "the offer store's copy")
        else:
            nc("grant scope of every offer (update_guards.enforce_grant_scope)",
               ("the completed-grant records could not be read from the control store: " + grants_note["error"]) if "error" in grants_note else
               "the data authority's completed-grant records are in the control store, not in a file of the run; pass "
               "--grants-from-control-store while the control store runs (with --offer-store a copy is kept for later runs); "
               "the checker reports the run as not judged without them")
        for oid, kept in retained.items():
            pub = str((kept.get("auth") or {}).get("pubkey_hex", ""))
            if pub:
                grant_identities[int(kept["node_id"])] = hashlib.sha256(bytes.fromhex(pub)).hexdigest()

    # ---- the independent checker over the prefix ----
    kit_records = {f: records[f][: cut[f]] for f in all_fragments}
    new_states: dict[int, Any] | None = {} if (prune_verified and store.root is not None) else None
    kit_kwargs: dict[str, Any] = dict(
        genesis_dir=gdir, sealed_policy=lth, records_by_fragment=kit_records,
        record_proofs={k: p for k, p in proof_for_kit.items() if int(k.split(":")[1]) <= cut[int(k.split(":")[0])]},
        submissions=(), retained_offers=retained, learner_receipts=(), install_journals=journal_rows,
        update_guards=guards, replay_fragments=selected, published_blobs=LazyBlobs(published),
        require_home_proofs=True, require_whole_record_signatures=True, require_learner_signatures=True,
        grant_records=grant_records, grant_identities=grant_identities or None,
        initial_states=(resume_states if resume_states else None),
        state_out=new_states,
    )
    t_kit = time.time()
    rep = KIT.verify_fleet_independent(**kit_kwargs)
    kit_seconds = time.time() - t_kit
    kit_report = rep.to_dict()
    kit_div = [dict(d.to_dict(), source="independent_checker") for d in rep.divergences]

    per_fragment: dict[str, Any] = {}
    fully = 0
    for f in all_fragments:
        info = rep.per_fragment.get(f, {})
        ok = bool(info.get("replay_ok"))
        named = any(int(d["fragment_id"]) == f for d in kit_div)
        if f in selected_set and cut[f] > 0 and not ok and not named:
            lay = layouts[f]
            nc(f"replay of fragment {f} versions 1..{cut[f]}",
               ("the checker rebuilds a router snapshot only from a simulated learner's submission log (`submissions`); "
                "it does not read a retained router snapshot, and stops this fragment's replay without a divergence"
                if lay.is_router_fragment else
                "the checker stopped this fragment's replay without naming a divergence for it"))
        whole = f in selected_set and collected[f] > 0 and cut[f] == collected[f] and ok
        fully += 1 if whole else 0
        per_fragment[str(f)] = {"router": bool(layouts[f].is_router_fragment), "numel": int(layouts[f].numel), "selected": f in selected_set,
                                "collected_versions": collected[f], "given_to_checker": cut[f], "replay_ok": ok,
                                "replayed_all_collected": whole, "updates": info.get("updates"), "noops": info.get("noops")}
    divergences = own_div + kit_div

    # ---- prune verified offers & blobs from offer_store once verified exact ----
    pruned_stats: dict[str, int] | None = None
    if prune_verified and store.root is not None:
        pruned_stats = {"packets": 0, "published": 0, "offers": 0, "bytes": 0}
        div_frags = {int(d.get("fragment_id", -1)) for d in divergences}
        for f in selected:
            if (
                per_fragment[str(f)]["replay_ok"]
                and f not in div_frags
                and -1 not in div_frags
                and new_states is not None
                and f in new_states
                and cut[f] > resume_v.get(f, 0)
            ):
                store.save_verified_state(f, run_id=run_id, genesis_identity=identity, state=new_states[f])
                resume_v[f] = cut[f]

        # Determine every packet/published CID and offer ID still needed by any unverified version
        needed_packets: set[str] = set()
        needed_published: set[str] = set()
        needed_offers: set[tuple[int, str]] = set()
        for f in all_fragments:
            rv = resume_v.get(f, 0)
            for rec in records[f][rv:]:
                if str(rec.blob_cid):
                    needed_published.add(str(rec.blob_cid))
                for c in rec.contributors:
                    oid = str(c.offer_id)
                    needed_offers.add((f, oid))
                    orow = offer_rows.get(oid)
                    if orow is not None:
                        for pk in json.loads(orow["packets_json"]):
                            needed_packets.add(str(pk["cid"]))
        # Also preserve offers sitting in store for versions not yet committed in any record
        all_recorded_oids: set[tuple[int, str]] = set()
        for f in all_fragments:
            for rec in records[f]:
                for c in rec.contributors:
                    all_recorded_oids.add((f, str(c.offer_id)))
        for orow in store.offers():
            ofid = int(orow["fragment_id"])
            oid = str(orow["offer_id"])
            if (ofid, oid) not in all_recorded_oids:
                needed_offers.add((ofid, oid))
                for pk in json.loads(orow["packets_json"]):
                    needed_packets.add(str(pk["cid"]))

        # Prune packets, offers, and published blobs referenced ONLY by verified versions <= resume_v[f]
        pruned_pkt_cids: set[str] = set()
        pruned_pub_cids: set[str] = set()
        for f, rv in resume_v.items():
            if rv <= 0:
                continue
            for rec in records[f][:rv]:
                bcid = str(rec.blob_cid or "")
                if bcid and bcid not in needed_published and bcid not in pruned_pub_cids:
                    p_pub = store.path("published", bcid)
                    if p_pub is not None:
                        pruned_stats["bytes"] += store.remove_file(p_pub)
                        pruned_stats["published"] += 1
                    pruned_pub_cids.add(bcid)
                for c in rec.contributors:
                    oid = str(c.offer_id)
                    if (f, oid) in needed_offers:
                        continue
                    orow = offer_rows.get(oid)
                    if orow is not None:
                        for pk in json.loads(orow["packets_json"]):
                            pcid = str(pk["cid"])
                            if pcid not in needed_packets and pcid not in pruned_pkt_cids:
                                p_pkt = store.path("packets", pcid)
                                if p_pkt is not None:
                                    pruned_stats["bytes"] += store.remove_file(p_pkt)
                                    pruned_stats["packets"] += 1
                                pruned_pkt_cids.add(pcid)
                    safe = "".join(ch for ch in oid if ch.isalnum() or ch in "-_.")[:160]
                    p_off = store.root / "offers" / f"f{int(f)}" / f"{safe}.json"
                    if p_off.is_file():
                        pruned_stats["bytes"] += store.remove_file(p_off)
                        pruned_stats["offers"] += 1

    replayed_versions = sum(cut[f] for f in selected if per_fragment[str(f)]["replay_ok"])
    incomplete = [f for f in selected if collected[f] > 0 and not per_fragment[str(f)]["replayed_all_collected"]]
    exact = not divergences
    return {
        "exact": exact,
        "versions": sum(collected.values()),
        "fragments_replayed_all": fully, "fragments_total": len(all_fragments),
        "accepted_offers": int(kit_report.get("accepted_offers_checked", 0)),
        "divergence_count": len(divergences),
        "replayed_versions": replayed_versions,
        "selected_fragments_not_replayed_over_all_versions": incomplete,
        "exit_code": (1 if divergences else (0 if (replayed_versions > 0 and not incomplete) else 3)),
        "not_checked": not_checked,
        "divergences": divergences[:max_divergences],
        "signed_records": {"records": sum(collected.values()), "home_signatures_verified": sig_ok["first"],
                           "whole_record_signatures_verified": sig_ok["whole"], "blobs": blobs, "journals": j_stats,
                           "journal_files": journal_notes},
        "per_fragment": per_fragment,
        "independent_checker": {"seconds": round(kit_seconds, 2), "report": kit_report,
                                "arguments": {"require_home_proofs": True, "require_whole_record_signatures": True,
                                              "require_learner_signatures": True, "submissions": 0, "learner_receipts": 0,
                                              "retained_offers": len(retained), "install_journals": len(journal_rows),
                                              "published_blobs": len(published), "replay_fragments": list(selected),
                                              "grant_records": None if grant_records is None else len(grant_records)}},
        "collection": {"work_dir": str(work), "run_id": run_id, "genesis_dir": str(gdir), "genesis_identity": identity,
                       "relays": got["relays"], "offers_on_relays": len(got["envelopes"]), "offers_known": len(offer_rows),
                       "offer_store": None if store.root is None else (
                           {"dir": str(store.root), "added": store.added}
                           | ({"pruned": pruned_stats} if pruned_stats is not None else {})
                       ),
                       "refused_offers_of_the_replayed_versions": refused_offers,
                       "max_versions": max_versions, "fragments": list(selected), "grants": grants_note},
        "sealed": {k: lth.get(k) for k in ("exact_publication", "offer_coding", "outer_arithmetic", "successor_profile", "keep_blobs",
                                           "checkpoint_every_steps", "checkpoint_every_seconds", "publication_zstd_level", "n_fragments", "n_homes")}
                  | {"update_guards.enabled": bool(isinstance(guards, _MappingABC) and guards.get("enabled")),
                     "update_guards.recorded_ledger": bool(isinstance(guards, _MappingABC) and guards.get("recorded_ledger")),
                     "update_guards.enforce_grant_scope": grants_note["sealed_enforce_grant_scope"]},
        "seconds": round(time.time() - t_start, 2),
        "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == "darwin" else 1024),
    }


def print_result(res: Mapping[str, Any], first: int = 10) -> None:
    for item in res["not_checked"]:
        print(f"NOT_CHECKED {item['what']}: {item['why']}")
    print(f"CHECK_TRUNK exact={'true' if res['exact'] else 'false'} versions={res['versions']} "
          f"fragments={res['fragments_replayed_all']} of {res['fragments_total']} accepted_offers={res['accepted_offers']} "
          f"divergences={res['divergence_count']}")
    for d in res["divergences"][:first]:
        print(f"DIVERGENCE [{d['source']}] {d['kind']} fragment={d['fragment_id']} version={d['version']} "
              f"expected={str(d['expected'])[:160]} actual={str(d['actual'])[:160]}"
              + (f" offer={d['offer_id']}" if d.get("offer_id") else "") + (f" detail={str(d['detail'])[:200]}" if d.get("detail") else ""))
    if res["divergence_count"] > first:
        print(f"... {res['divergence_count'] - first} more divergences (the report holds the first {len(res['divergences'])})")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--learner-work", action="append", default=[])
    ap.add_argument("--root-pub", required=True, help="the pinned root key file (outside the work directory)")
    ap.add_argument("--fragments", default=None, help="replay only these fragments, e.g. 0,1,5-7 (records of all are still read)")
    ap.add_argument("--max-versions", type=int, default=None, help="only versions 1..N of every fragment")
    ap.add_argument("--out", required=True)
    ap.add_argument("--offer-store", default=None, help="a directory OUTSIDE the run that keeps the offers and blobs the relays drop")
    ap.add_argument("--scratch", default=None, help="where the stores are copied to (default: a new temporary directory, removed)")
    ap.add_argument("--relay-dir", action="append", default=None, help="a relay's store directory (default: every WORK/volumes/*)")
    ap.add_argument("--genesis-dir", default=None, help="default: WORK/trunk_genesis")
    ap.add_argument("--grants-from-control-store", action="store_true",
                    help="read the completed-grant records from the run's control store (a read; needs the store running)")
    ap.add_argument("--prune-verified", action="store_true",
                    help="persist sha256-verified fragment resume state in --offer-store and prune verified offers/blobs")
    a = ap.parse_args(argv)
    work = Path(a.work_dir)
    out = Path(a.out)
    try:
        roots = [work.resolve()] + [Path(p).resolve() for p in a.learner_work]
        if any(_inside(out, r) for r in roots):
            raise Refused(f"--out {out} is inside the run: this command writes nothing there")
        if a.max_versions is not None and a.max_versions < 1:
            raise Refused("--max-versions must be at least 1")
        res = run_check(
            work=work, learner_works=[Path(p) for p in a.learner_work], root_pub=Path(a.root_pub),
            fragments=parse_fragments(a.fragments), max_versions=a.max_versions,
            offer_store=Path(a.offer_store) if a.offer_store else None, scratch=Path(a.scratch) if a.scratch else None,
            relay_dirs=[Path(p) for p in a.relay_dir] if a.relay_dir else None,
            genesis_dir=Path(a.genesis_dir) if a.genesis_dir else None, grants_from_store=bool(a.grants_from_control_store),
            prune_verified=bool(a.prune_verified))
    except Refused as exc:
        print(f"CHECK_TRUNK_REFUSED {exc}", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print_result(res)
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
