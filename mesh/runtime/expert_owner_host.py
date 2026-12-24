"""An expert owner host: the operator-run process that writes expert state.

``python -m mesh.runtime.expert_owner_host host ...`` runs on a trusted host.
It keeps a leased liveness record in the control store, reads the
validator-signed owner host map (mesh/runtime/expert_owner_hosts.py) and runs
one slot worker process for every owner slot the map gives to this host's key.

A slot worker is the kit's expert owner for the experts of that slot (expert
``e`` of every layer with ``e % slots == slot``): the kit's fold bridge,
controller and evidence inbox, the kit's relay client with deferred
acknowledgement, and nothing of its own in the fold.  It holds no model and
needs no accelerator.  Public learners deliver signed evidence to the slot's
mailbox and pull the versions the worker publishes.  The kit's runtime inside
the worker is built over the slot's experts only (numbered locally); expert
ids are translated at the wire boundary.

Durable state and takeover.  Before a fold's result is published the worker
appends the fold's exact inputs (the evidence rows it folded, in order) and
the resulting version and checksum to a journal in ``--state-dir`` and syncs
it.  A worker that starts on a slot (a restart, or another host taking the
slot over after the map moved it) rebuilds the slot by replaying the journal
through the same fold, checks every replayed version against the recorded
checksum, publishes a last version the relays do not have yet, and only then
reads the slot's mailbox (on the relay the sealed relay list gives that slot
number, whichever host holds it).  Evidence is acknowledged to the relay only after
the fold that consumed it is in the journal and published, so every
acknowledged row is either in the journal or was refused by a rule; rows not
yet folded are still in the relay mailbox and are delivered to the new
holder.  The journal is one file per holder term; a holder seals how many
entries of earlier terms it used.  ``--state-dir`` must therefore be storage
every owner host can reach (a shared or replicated volume).

Not done here (stated, not hidden):
* The journal is replayed from the slot's first version; it is not yet
  compacted by a full state checkpoint, so takeover time grows with the
  number of folds.  (The kit's own state dictionaries cannot be used for
  that from this process: they call into the distributed training process
  group, which a dedicated owner does not have.)
* The first version of each expert is a deterministic placeholder bank
  (``deterministic_genesis_codes``); importing the run's exported expert bank
  is not wired.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

from mesh.runtime import said_hooks as _said_hooks

JOURNAL_MAGIC = b"OHJ1"


# ------------------------------------------------------------------ helpers

def proc_status_bytes(pid: int | None = None) -> dict[str, int]:
    """Kernel-reported resident set and its high-water mark for a process, in bytes."""
    out = {"vm_hwm_bytes": 0, "vm_rss_bytes": 0}
    try:
        text = Path(f"/proc/{pid or os.getpid()}/status").read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.startswith("VmHWM:"):
                out["vm_hwm_bytes"] = int(line.split()[1]) * 1024
            elif line.startswith("VmRSS:"):
                out["vm_rss_bytes"] = int(line.split()[1]) * 1024
    except OSError:
        try:
            import resource

            peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            # Linux reports kilobytes, macOS bytes.
            out["vm_hwm_bytes"] = peak if sys.platform == "darwin" else peak * 1024
        except Exception:  # noqa: BLE001
            pass
    return out


def _write_json_atomic(path: Path, doc: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    os.replace(tmp, path)


def load_or_create_host_seed(key_dir: Path) -> bytes:
    """The host's own key (``host.seed``, 32 raw bytes, mode 0600).  The public
    key is written beside it as hex so the operator can put it on the
    validators' allow list."""
    from nacl.signing import SigningKey

    key_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    seed_path = key_dir / "host.seed"
    if seed_path.is_file():
        seed = seed_path.read_bytes()
        if len(seed) != 32:
            raise SystemExit(f"{seed_path} is not a 32-byte seed")
    else:
        seed = os.urandom(32)
        fd = os.open(str(seed_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(seed)
    (key_dir / "host.pub").write_text(bytes(SigningKey(seed).verify_key).hex() + "\n", encoding="utf-8")
    return seed


def slot_shape(run_object: dict) -> dict[str, int]:
    """Expert geometry of the sealed shape: layers, experts per layer, sizes, rank."""
    from mesh.participant.backends.synthetic.layout import shape_dict, shape_geometry

    shape_id = str(run_object["model"]["shape_id"])
    cfg = shape_dict(shape_id)
    geom = dict(run_object.get("geometry") or shape_geometry(shape_id))
    return {
        "layers": int(geom["layers"]),
        "experts": int(geom["experts"]),
        "d_in": int(cfg.get("moe_latent_dim") or cfg["d_model"]),
        "inter": int(cfg["moe_intermediate_size"]),
        "rank": int(run_object["model"].get("adapter_rank", 32)),
    }


def deterministic_genesis_codes(layer: int, expert: int, inter: int, d_in: int):
    """Placeholder first version: valid 2:4 sparse ternary codes, a different
    pattern per expert.  NOT the model's exported expert bank."""
    import torch

    up = torch.zeros((inter, d_in), dtype=torch.int8)
    dn = torch.zeros((d_in, inter), dtype=torch.int8)
    p = (int(layer) * 31 + int(expert) * 7) % 4
    up[:, p::4] = 1
    up[:, (p + 1) % 4::4] = -1
    dn[:, (p + 2) % 4::4] = -1
    dn[:, (p + 3) % 4::4] = 1
    return up, dn


# ------------------------------------------------------------------ journal

class FoldJournal:
    """Append-only, checksummed record of every fold's inputs and result.

    One series of files per holder term in the slot's directory.  A holder
    appends only to its own term's files, so two holders never write one
    file, even when a holder that lost the slot has not noticed yet.  The
    first record of every file is a seal: how many entries of each earlier
    term this holder used.  Later readers use exactly that many, so an entry
    a deposed holder appended after it was replaced (a fold it could no
    longer publish) is ignored by everyone.

    Entries of a term are numbered from 0.  A term's first file is
    ``folds.t000001.journal``; after a checkpoint the holder starts a new
    file ``folds.t000001.b000000042.journal`` whose first entry has number
    42, and files whose entries a durable checkpoint covers can be deleted
    (``drop_covered``).  Without a checkpoint nothing is ever deleted.
    """

    def __init__(self, slot_dir: Path, term: int = 0) -> None:
        self.dir = Path(slot_dir)
        self.term = int(term)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"folds.t{self.term:06d}.journal"
        self._fh = None
        self.bytes_written = 0
        self.entries_written = 0
        self._used: dict[int, int] = {}
        self._own_valid_bytes = 0
        self._own_entries = 0          # entries of this term, in all its files (the next entry's number)
        self._own_last_path: Path | None = None
        self.files_deleted = 0
        self.bytes_deleted = 0
        # Called with (file name, offset, record bytes) after a record is written and synced
        # (expert_owner_host_replica.py); None: nothing else happens.
        self.on_record = None

    def _wrote(self, offset: int, rec: bytes) -> None:
        if self.on_record is not None:
            self.on_record(self.path.name, int(offset), rec)

    @staticmethod
    def _read_file(path: Path) -> tuple[list[dict[str, Any]], int]:
        from mesh.wire import cbor

        out: list[dict[str, Any]] = []
        try:
            raw = path.read_bytes()
        except OSError:
            return out, 0
        pos = 0
        while pos + 12 <= len(raw):
            if raw[pos:pos + 4] != JOURNAL_MAGIC:
                break
            n, crc = struct.unpack_from("<II", raw, pos + 4)
            body = raw[pos + 12:pos + 12 + n]
            if len(body) != n or (zlib.crc32(body) & 0xFFFFFFFF) != crc:
                # A torn last record: the fold it describes was never published.
                break
            out.append(cbor.decode(body))
            pos += 12 + n
        return out, pos

    @staticmethod
    def _parse_name(name: str) -> tuple[int, int] | None:
        """(term, number of the file's first entry) of a journal file name."""
        if not (name.startswith("folds.t") and name.endswith(".journal")):
            return None
        mid = name[len("folds.t"):-len(".journal")]
        try:
            if ".b" in mid:
                t, base = mid.split(".b", 1)
                return int(t), int(base)
            return int(mid), 0
        except ValueError:
            return None

    def _files(self) -> dict[int, list[tuple[int, Path]]]:
        terms: dict[int, list[tuple[int, Path]]] = {}
        for p in self.dir.glob("folds.t*.journal"):
            parsed = self._parse_name(p.name)
            if parsed is None or parsed[0] > self.term:
                continue
            terms.setdefault(parsed[0], []).append((parsed[1], p))
        for t in terms:
            terms[t].sort()
        return terms

    @classmethod
    def read_slot(cls, slot_dir: Path, *, up_to_term: int | None = None) -> list[dict[str, Any]]:
        """Every fold entry that counts and is still on disk, in order, across holder terms."""
        return cls(slot_dir, up_to_term if up_to_term is not None else 1 << 30)._read(create=False)

    def read_by_term(self) -> dict[int, tuple[int, list[dict[str, Any]]]]:
        """``{term: (number of the first entry still on disk, entries that count)}``."""
        records: dict[int, tuple[int, list[dict[str, Any]]]] = {}
        seals: dict[int, dict[int, int]] = {}
        for t, files in self._files().items():
            first = files[0][0]
            entries: list[dict[str, Any]] = []
            for base, p in files:
                recs, valid = self._read_file(p)
                if recs and recs[0].get("kind") == "seal":
                    seals.setdefault(t, {int(k): int(v) for k, v in (recs[0].get("prior") or {}).items()})
                    recs = recs[1:]
                recs = [r for r in recs if r.get("kind", "fold") == "fold"]
                if not recs:
                    continue          # a file that holds only its seal
                if base != first + len(entries):
                    # A gap between files: what follows cannot be numbered.
                    break
                entries.extend(recs)
                if t == self.term:
                    self._own_valid_bytes = valid
                    self._own_last_path = p
            records[t] = (first, entries)
            if t == self.term:
                self._own_entries = first + len(entries)
        out: dict[int, tuple[int, list[dict[str, Any]]]] = {}
        self._used = {}
        self.counted: dict[int, int] = {}      # term -> how many of its entries count (by number, on disk or not)
        ordered = sorted(records)
        for t in ordered:
            first, entries = records[t]
            limit = None
            for later in ordered:
                if later > t and t in seals.get(later, {}):
                    limit = seals[later][t]
                    break
            counted = first + len(entries)
            if limit is not None:
                entries = entries[:max(0, limit - first)]
                counted = min(counted, limit)
            if t != self.term:
                self._used[t] = counted
            self.counted[t] = counted
            out[t] = (first, entries)
        # A later term's seal also names earlier terms whose files are gone (covered by a checkpoint).
        for later in ordered:
            for t, n in seals.get(later, {}).items():
                if t not in out and t < self.term:
                    self._used.setdefault(t, n)
        return out

    def _read(self, *, create: bool) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _t, (_first, entries) in sorted(self.read_by_term().items()):
            out.extend(entries)
        return out

    def read_all(self) -> list[dict[str, Any]]:
        return self._read(create=False)

    def coverage_now(self) -> dict[int, int]:
        """How many entries of each term exist and count, right now (this term's own included)."""
        cov = dict(self._used)
        cov[self.term] = int(self._own_entries)
        return cov

    def _write_seal(self) -> None:
        from mesh.wire import cbor

        body = cbor.encode({"kind": "seal", "term": self.term, "prior": {str(t): n for t, n in sorted(self._used.items())}})
        rec = JOURNAL_MAGIC + struct.pack("<II", len(body), zlib.crc32(body) & 0xFFFFFFFF) + body
        offset = self._fh.tell()
        self._fh.write(rec)
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._wrote(offset, rec)

    def open_for_append(self, *, used_override: Mapping[int, int] | None = None) -> None:
        """``used_override``: for earlier terms, count only this many entries (a holder that
        starts from a checkpoint drops what was journalled after it and never published)."""
        self.read_by_term()
        if used_override:
            for t, n in used_override.items():
                if int(t) != self.term:
                    self._used[int(t)] = int(n)
        path = self._own_last_path or self.path
        fresh = not path.is_file() or path.stat().st_size == 0
        if not fresh and path.stat().st_size != self._own_valid_bytes:
            with open(path, "r+b") as fh:
                fh.truncate(self._own_valid_bytes)
            fresh = self._own_valid_bytes == 0
        self.path = path
        self._fh = open(path, "ab")
        if fresh:
            self._write_seal()

    def append(self, entry: dict[str, Any]) -> int:
        from mesh.wire import cbor

        body = cbor.encode(dict(entry, kind="fold"))
        rec = JOURNAL_MAGIC + struct.pack("<II", len(body), zlib.crc32(body) & 0xFFFFFFFF) + body
        offset = self._fh.tell()
        self._fh.write(rec)
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._wrote(offset, rec)
        self.bytes_written += len(rec)
        self.entries_written += 1
        self._own_entries += 1
        return len(rec)

    def start_new_file(self) -> None:
        """Continue this term in a new file (called after a checkpoint, so that the files
        the checkpoint covers can be deleted)."""
        if self._fh is None:
            return
        parsed = self._parse_name(self.path.name)
        if parsed is not None and parsed[1] == self._own_entries:
            return                # the current file has no entry yet: keep writing to it
        self._fh.close()
        self.path = self.dir / f"folds.t{self.term:06d}.b{self._own_entries:09d}.journal"
        self._fh = open(self.path, "ab")
        self._write_seal()

    def drop_covered(self, coverage: Mapping[int, int], *, keep_bytes: int = 0, allow=None) -> int:
        """Delete journal files all of whose entries a durable checkpoint covers
        (``coverage[term]`` entries of each term).  Never the file being appended to.
        ``keep_bytes``: covered files are deleted oldest first, and only while the slot's journal
        files together are larger than this (a holder that sends journal records to a standby keeps
        that much, so a standby that was away is sent what it missed instead of a whole copy)."""
        # ``allow(path)``: a further condition a covered file must meet (--journal-history verified).
        if int(keep_bytes) > 0:
            return self._drop_covered_over(coverage, int(keep_bytes), allow)
        dropped = 0
        for t, files in self._files().items():
            covered = int(coverage.get(t, 0))
            for i, (base, p) in enumerate(files):
                if self._fh is not None and p == self.path:
                    continue
                end = files[i + 1][0] if i + 1 < len(files) else None
                if end is None:
                    if t == self.term:
                        continue
                    recs, _valid = self._read_file(p)
                    end = base + sum(1 for r in recs if r.get("kind", "fold") == "fold")
                if end <= covered and (allow is None or allow(p)):
                    try:
                        size = p.stat().st_size
                        p.unlink()
                        dropped += 1
                        self.files_deleted += 1
                        self.bytes_deleted += size
                    except OSError:
                        pass
        return dropped

    def _drop_covered_over(self, coverage: Mapping[int, int], keep_bytes: int, allow=None) -> int:
        candidates: list[tuple[int, int, Path, int]] = []
        total = 0
        for t, files in self._files().items():
            covered = int(coverage.get(t, 0))
            for i, (base, p) in enumerate(files):
                try:
                    size = p.stat().st_size
                except OSError:
                    continue
                total += size
                if self._fh is not None and p == self.path:
                    continue
                end = files[i + 1][0] if i + 1 < len(files) else None
                if end is None:
                    if t == self.term:
                        continue
                    recs, _valid = self._read_file(p)
                    end = base + sum(1 for r in recs if r.get("kind", "fold") == "fold")
                if end <= covered and (allow is None or allow(p)):
                    candidates.append((t, base, p, size))
        dropped = 0
        for _t, _base, p, size in sorted(candidates):
            if total <= keep_bytes:
                break
            try:
                p.unlink()
            except OSError:
                continue
            total -= size
            dropped += 1
            self.files_deleted += 1
            self.bytes_deleted += size
        return dropped

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass


# --------------------------------------------------------------- checkpoints

CHECKPOINT_DOMAIN = b"mesh/expert-owner-host/slot-checkpoint/v1\x00"
RECENT_FOLDS_KEPT = 4
# What the kit keeps per expert besides the tensors, and a later fold depends on: which
# sequence of every contributor was consumed last, the version lineage, the issued version
# and scale counters (bridge), and the per-expert counters of the layer runtime.  Found by
# comparing a restored holder with one that never lost the slot, fold by fold
# (tests/runtime/test_expert_owner_host_checkpoint.py).
_BRIDGE_PER_EXPERT = (
    "_base_lineage", "_sparse_consumed_sequences", "_consumed_evidence_sequences", "_issued_versions",
    "_issued_scales", "_issued_restart_floors", "_restart_applied_versions", "_apply_generations",
    "_stale_anchor_slots", "_lineage_epochs", "_lineage_token_weights", "_lineage_clock_stamps",
)
_RUNTIME_PER_EXPERT = ("epochs", "head_epochs", "install_epochs", "last_fold_steps", "next_fold_steps", "decay_products")


class CheckpointError(Exception):
    pass


class SlotCheckpointStore:
    """Durable checkpoints of a slot's expert state, so a new holder does not
    replay the journal from the first version.

    A checkpoint is one file per expert (everything the next fold of that
    expert depends on: the full precision masters, the codes, the scales, the
    version, the last evidence row of every contributor, the recent version
    lineage) and one manifest per holder term.  The manifest names the file
    and digest of every expert it covers, says how many journal entries of
    each term are reflected in those files, and is signed with the holder's
    host key.  Only experts that changed since the last checkpoint are
    written again.  A holder writes only its own term's manifest and files,
    so a holder that lost the slot cannot overwrite the next holder's.
    """

    def __init__(self, slot_dir: Path, *, term: int, slot: int, run_id: str) -> None:
        self.dir = Path(slot_dir) / "checkpoint"
        self.term = int(term)
        self.slot = int(slot)
        self.run_id = str(run_id)
        self.experts: dict[str, dict[str, Any]] = {}     # wire_key -> manifest row, as of the last write or load
        self.seq = 0
        self.writes = 0
        self.bytes_written = 0
        self.last_write_ms = 0.0
        self.last_bytes = 0
        self.loaded: dict[str, Any] = {}

    def _manifest_path(self, term: int) -> Path:
        return self.dir / f"manifest.t{int(term):06d}.cbor"

    @staticmethod
    def _sha256_file(path: Path) -> tuple[str, int]:
        import hashlib

        h = hashlib.sha256()
        n = 0
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(8 << 20)
                if not chunk:
                    break
                h.update(chunk)
                n += len(chunk)
        return h.hexdigest(), n

    def _fsync_dir(self) -> None:
        try:
            fd = os.open(str(self.dir), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass

    # -- write ---------------------------------------------------------------
    def write(self, *, host_seed: bytes, changed: Mapping[str, dict[str, Any]], coverage: Mapping[int, int],
              total_folds: int) -> dict[str, Any]:
        """``changed[wire_key]`` is the full state of an expert that moved since the last checkpoint."""
        import torch
        from nacl.signing import SigningKey

        from mesh.wire import cbor

        t0 = time.monotonic()
        self.dir.mkdir(parents=True, exist_ok=True)
        rows = dict(self.experts)
        wrote = 0
        for wk, state in changed.items():
            name = f"{wk}.t{self.term:06d}.v{int(state['version']):09d}.bin"
            tmp = self.dir / (name + ".tmp")
            with open(tmp, "wb") as fh:
                torch.save(state, fh)
                fh.flush()
                os.fsync(fh.fileno())
            digest, nbytes = self._sha256_file(tmp)
            os.replace(tmp, self.dir / name)
            rows[wk] = {"file": name, "sha256": digest, "bytes": int(nbytes),
                        "version": int(state["version"]), "checksum": str(state["checksum"])}
            wrote += nbytes
        # Experts taken over from an earlier term's checkpoint and not changed since: give their
        # files a name of this term (a link, no copy), so that nothing this manifest names can be
        # deleted by the earlier holder if it is still running and has not noticed it lost the slot.
        own_tag = f".t{self.term:06d}."
        for wk, row in list(rows.items()):
            if own_tag in str(row["file"]):
                continue
            name = f"{wk}{own_tag}v{int(row['version']):09d}.bin"
            src, dst = self.dir / str(row["file"]), self.dir / name
            if not dst.exists():
                try:
                    os.link(src, dst)
                except OSError:
                    import shutil

                    shutil.copyfile(src, dst)
            rows[wk] = dict(row, file=name)
        self.seq += 1
        body = {
            "v": 1, "run_id": self.run_id, "slot": self.slot, "term": self.term, "seq": int(self.seq),
            "coverage": {str(int(t)): int(n) for t, n in sorted(coverage.items())},
            "experts": rows, "total_folds": int(total_folds), "ts_ms": int(time.time() * 1000),
            "host_pubkey": bytes(SigningKey(bytes(host_seed)).verify_key),
        }
        raw_body = cbor.encode(body)
        sig = SigningKey(bytes(host_seed)).sign(CHECKPOINT_DOMAIN + raw_body).signature
        mpath = self._manifest_path(self.term)
        tmp = mpath.with_name(mpath.name + ".tmp")
        with open(tmp, "wb") as fh:
            fh.write(cbor.encode({"body": raw_body, "sig": bytes(sig)}))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, mpath)
        self._fsync_dir()
        # Only now is the previous state of the rewritten experts unneeded.
        # A holder deletes only files of its own term or of earlier terms, never a later holder's.
        referenced = {r["file"] for r in rows.values()}
        for old in self.dir.glob("*.bin"):
            if old.name in referenced:
                continue
            try:
                if int(old.name.rsplit(".t", 1)[1][:6]) <= self.term:
                    old.unlink()
            except (OSError, ValueError, IndexError):
                pass
        for old in self.dir.glob("manifest.t*.cbor"):
            if old != mpath:
                try:
                    if int(old.name[len("manifest.t"):-len(".cbor")]) < self.term:
                        old.unlink()
                except (OSError, ValueError):
                    pass
        self.experts = rows
        self.writes += 1
        self.bytes_written += wrote
        self.last_bytes = wrote
        self.last_write_ms = (time.monotonic() - t0) * 1000.0
        return {"seq": self.seq, "experts_written": len(changed), "bytes": wrote, "ms": round(self.last_write_ms, 2)}

    # -- load ----------------------------------------------------------------
    def read_manifests(self) -> list[dict[str, Any]]:
        """Every manifest on disk whose signature verifies, newest term first."""
        from nacl.signing import VerifyKey

        from mesh.wire import cbor

        out = []
        for p in self.dir.glob("manifest.t*.cbor"):
            try:
                obj = cbor.decode(p.read_bytes())
                raw_body, sig = bytes(obj["body"]), bytes(obj["sig"])
                body = cbor.decode(raw_body)
                VerifyKey(bytes(body["host_pubkey"])).verify(CHECKPOINT_DOMAIN + raw_body, sig)
                if str(body["run_id"]) != self.run_id or int(body["slot"]) != self.slot or int(body["term"]) > self.term:
                    continue
                out.append(body)
            except Exception:  # noqa: BLE001 - an unreadable or unsigned manifest counts for nothing
                continue
        out.sort(key=lambda b: (int(b["term"]), int(b["seq"])), reverse=True)
        return out

    def choose(self, usable) -> dict[str, Any] | None:
        """The newest manifest that ``usable(coverage)`` accepts and whose files all match their digests."""
        for body in self.read_manifests():
            cov = {int(t): int(n) for t, n in (body.get("coverage") or {}).items()}
            if not usable(cov):
                continue
            ok = True
            for wk, row in (body.get("experts") or {}).items():
                path = self.dir / str(row["file"])
                if not path.is_file() or self._sha256_file(path)[0] != str(row["sha256"]):
                    ok = False
                    break
            if ok:
                return body
        return None

    def load_expert(self, row: Mapping[str, Any]) -> dict[str, Any]:
        import torch

        return torch.load(self.dir / str(row["file"]), map_location="cpu", weights_only=False)


# ------------------------------------------------------- owner-side guard

def make_owner_evidence_guard(verifier: Any):
    """The owner's check of a learner's signed evidence delivery.

    The relay checks a delivery when it arrives: the learner's signature over
    exactly this payload and destination, a live relay-vouched session, a
    valid admission, not revoked.  The owner checks again when it reads its
    mailbox, and that can be much later: a row can wait in the mailbox through
    a takeover.  The full check is tied to the present (the statement expires
    with the session lease, the relay vouch it cites is superseded every few
    seconds, the session must still be the learner's current one), so a row
    that waited was refused and acknowledged: exactly the loss a takeover must
    not cause.

    A row that fails the full check is therefore checked on what does not
    decay: the statement is signed by the key in the learner's proof, binds
    this payload, destination and delivery, and that key holds a valid
    validator-signed admission that is not revoked or fenced now.  Whether the
    session was live at delivery was the relay's check, at delivery.
    """
    import hashlib
    from types import SimpleNamespace

    from nacl.signing import VerifyKey

    from mesh.control import learner_tier as LT
    from mesh.runtime.legacy_expert_binding import LearnerEvidenceGuard
    from mesh.wire import cbor

    class OwnerHostEvidenceGuard(LearnerEvidenceGuard):
        accepted_on_admission = 0
        accepted_on_ended_lease = 0

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            # Every delivery this owner refused, by the delivery's own identity:
            # what the proof compares with the learners' receipts.
            self.refused_deliveries: list[dict] = []
            self._delivery = ""

        def _note_refusal(self, reason: str, detail: str = "", cid: int = -1) -> None:
            if len(self.refused_deliveries) < 20000:
                self.refused_deliveries.append({
                    "delivery": self._delivery, "composer_id": int(cid), "reason": str(reason),
                    "detail": str(detail)[:200], "ts": round(time.time(), 3),
                })

        def signer_may_name(self, verified, composer_id):
            """The signer may name an id of its session's lease: the lease it
            holds now, or, for a session that has ended since the relay took the
            delivery, the lease the relay recorded when it released it."""
            if super().signer_may_name(verified, composer_id):
                return True
            cid = int(composer_id)
            pid = verified.get("participant_id") if isinstance(verified, dict) else getattr(verified, "participant_id", None)
            inc = verified.get("incarnation") if isinstance(verified, dict) else getattr(verified, "incarnation", None)
            epoch = verified.get("session_epoch") if isinstance(verified, dict) else getattr(verified, "session_epoch", None)
            try:
                from mesh.runtime import expert_owner_hosts as _OH

                store = self._verifier.admission_store
                leases = _OH.read_ended_leases(store.store, str(store.ro["run_id"]), str(pid)) if pid else []
            except Exception as exc:  # noqa: BLE001
                leases = []
                self.last_naming_detail = f"{getattr(self, 'last_naming_detail', '')} ended_leases_error={type(exc).__name__}"
            for lease in leases:
                # The ended session is the one of the proof or a later one of the same learner:
                # a session reopened while its pointer still exists keeps its composer ids
                # under a new epoch, and only the last epoch is recorded when it ends.
                if (
                    inc is not None and int(lease["incarnation"]) == int(inc)
                    and epoch is not None and int(lease["session_epoch"]) >= int(epoch)
                    and lease["composer_base"] > 0
                    and lease["composer_base"] <= cid < lease["composer_base"] + lease["composer_count"]
                ):
                    OwnerHostEvidenceGuard.accepted_on_ended_lease += 1
                    return True
            self.last_naming_detail = f"{getattr(self, 'last_naming_detail', '')} ended_leases={len(leases)}"
            self._note_refusal("signer_names_another_id", self.last_naming_detail, cid)
            return False

        def _as_delivered(self, *, auth_bytes, run_id, dest_composer, idempotency_key, payload_digest):
            obj = cbor.decode(bytes(auth_bytes))
            body, sig, proof_bytes = obj["body"], obj["sig"], obj["learner_proof"]
            if (
                body["run_id"] != str(run_id)
                or int(body["dest_composer"]) != int(dest_composer)
                or body["idempotency_key"] != str(idempotency_key)
                or bytes(body["payload_digest"]) != bytes(payload_digest)
                or bytes(body["proof_digest"]) != hashlib.sha256(bytes(proof_bytes)).digest()
            ):
                raise ValueError("statement is not for this delivery")
            pid, inc = str(body["participant_id"]), int(body["incarnation"])
            leaf = LT.decode_session_proof(bytes(proof_bytes))["leaf"]
            if leaf["participant_id"] != pid or int(leaf["incarnation"]) != inc:
                raise ValueError("proof is for another participant")
            pub = bytes(leaf["node_pubkey"])
            VerifyKey(pub).verify(LT.DOMAIN_EXPERT_EVIDENCE + cbor.encode(body), bytes(sig))
            store = self._verifier.admission_store
            admit_raw, admit = store.read_admission_record(pid, incarnation=inc)
            if (
                bytes(admit["node_pubkey"]) != pub
                or hashlib.sha256(admit_raw).digest() != bytes(leaf["admission_record_digest"])
            ):
                raise ValueError("admission record is for another key")
            store.check_not_revoked_or_fenced(pid, inc)
            return SimpleNamespace(
                participant_id=pid, incarnation=inc, node_pubkey=pub, session_epoch=int(leaf["session_epoch"]),
            )

        def verify_signed_evidence(self, *, auth_bytes, run_id, dest_composer, idempotency_key, payload_digest, now_ms=None):
            self._delivery = str(idempotency_key)
            try:
                return super().verify_signed_evidence(
                    auth_bytes=auth_bytes, run_id=run_id, dest_composer=dest_composer,
                    idempotency_key=idempotency_key, payload_digest=payload_digest, now_ms=now_ms,
                )
            except Exception as first:  # noqa: BLE001
                try:
                    verified = self._as_delivered(
                        auth_bytes=auth_bytes, run_id=run_id, dest_composer=dest_composer,
                        idempotency_key=idempotency_key, payload_digest=payload_digest,
                    )
                except Exception as second:  # noqa: BLE001
                    self._note_refusal("statement_or_admission_invalid", f"{first!r} / {second!r}")
                    raise first from None
                self.rejected_count -= 1
                self.verified_count += 1
                OwnerHostEvidenceGuard.accepted_on_admission += 1
                return verified

    return OwnerHostEvidenceGuard(verifier)


# ------------------------------------------------ wire id <-> local id views

def restate_inherited_heads(*, stub, run_object, run_id: str, slot: int, term: int, slots: int, seed: bytes,
                            own_heads: Mapping[str, tuple[int, str]], frames_fn=None, timeout_s: float = 60.0) -> dict[str, Any]:
    """The holder of ``slot`` at ``term`` states again, under its own key and term, every head
    it inherited: each expert whose newest version on the relay is exactly the version and
    checksum of the holder's own rebuilt state (``own_heads``, from the journal replay: never a
    relay's word) and whose kept statement is an earlier holder's.  No fold, no state bytes: the
    relay keeps the new statement beside the same version, and a learner that has verified the map
    moving the slot installs the version under it.  Returns counts (for the status file)."""
    from mesh.runtime import expert_owner_hosts as OH
    from mesh.runtime.backbone import backbone_pb2 as pb
    from mesh.runtime.backbone import evl_writer_statements as EWS

    out: dict[str, Any] = {"listed": 0, "restated": 0, "already": 0, "skipped": {}, "calls": 0, "refused": []}

    def skip(why: str) -> None:
        out["skipped"][why] = int(out["skipped"].get(why, 0)) + 1

    relay_heads: dict[str, tuple[int, str]] = {}
    stmts: dict[tuple[str, int, str], bytes] = {}
    maps: dict[str, Any] = {}
    cursor = ""
    while True:
        md = [("x-mesh-evl-metadata-only", "1"), ("x-mesh-evl-cursor", cursor), ("x-mesh-evl-page-limit", "512"),
              (EWS.REQUEST_METADATA_KEY, "1")]
        more = False
        last = cursor
        for resp in stub.SyncExperts(
            pb.SyncExpertsRequest(run_id=str(run_id), composer_id=int(slot), want_all=True), metadata=md, timeout=timeout_s,
        ):
            for item in resp.items:
                kind = str(item.kind)
                if kind == EWS.KIND_OWNER_MAP:
                    raw = bytes(item.payload)
                    if 0 < len(raw) <= (1 << 20) and len(maps) < 64:
                        try:
                            maps[EWS.map_sha(raw)] = OH.verify_map_bytes(raw, run_object=run_object, slots=int(slots))
                        except Exception:  # noqa: BLE001 - a map without the validator quorum proves nothing
                            skip("map_refused")
                elif kind == EWS.KIND_STATEMENT:
                    if 0 < len(item.payload) <= OH.VERSION_HEAD_MAX_BYTES:
                        stmts[(str(item.wire_key), int(item.new_version), str(item.new_checksum))] = bytes(item.payload)
                else:
                    relay_heads[str(item.wire_key)] = (int(item.new_version), str(item.new_checksum))
                    last = max(last, str(item.wire_key))
            if resp.done:
                more = bool(resp.truncated)
        if not more or last == cursor:
            break
        cursor = last
    from nacl.signing import SigningKey

    own_pub = bytes(SigningKey(bytes(seed)).verify_key)
    todo: list[bytes] = []
    for wk in sorted(own_heads):
        ver, cks = int(own_heads[wk][0]), str(own_heads[wk][1])
        out["listed"] += 1
        if relay_heads.get(wk) != (ver, cks):
            skip("relay_head_is_not_this_hosts_state")
            continue
        prior = stmts.get((wk, ver, cks))
        body = OH.version_head_body(prior)
        if body is not None and int(body["term"]) == int(term) and bytes(body["host_pubkey"]) == own_pub:
            out["already"] += 1
            continue
        why, head = OH.restate_version_head(
            prior, host_seed=seed, run_id=str(run_id), slot=int(slot), term=int(term), slots=int(slots),
            wire_key=wk, new_version=ver, new_checksum=cks, maps=list(maps.values()),
        )
        if why:
            skip(why)
            continue
        todo.append(head)
    for i in range(0, len(todo), OH.HEAD_RESTATE_MAX_HEADS):
        chunk = todo[i:i + OH.HEAD_RESTATE_MAX_HEADS]
        payload = OH.pack_head_restatements(chunk)
        auth = OH.sign_writer_auth(host_seed=seed, run_id=str(run_id), slot=int(slot), term=int(term), payload=payload)
        idem = f"restate-{int(slot)}-{int(term)}-{hashlib.sha256(payload).hexdigest()[:24]}"
        if frames_fn is not None:
            frames = frames_fn(payload, auth, idem)
        else:
            frames = iter([pb.Frame(header=pb.Header(
                run_id=str(run_id), membership_epoch=0, composer_id=int(slot), node_id=int(slot), idempotency_key=idem,
                kind=OH.HEAD_RESTATE_KIND, total_bytes=len(payload), dtype="opaque", signed_rpc_auth=auth,
            ), payload=payload)])
        ack = stub.PublishState(frames, timeout=timeout_s)
        out["calls"] += 1
        if ack.accepted:
            out["restated"] += len(chunk)
        else:
            out["restated"] += int(ack.sequence or 0)
            out["refused"].append(str(ack.error)[:200])
    return out


class _BridgeView:
    """The kit bridge as the relay client sees it: asked by wire expert id."""

    def __init__(self, worker: "SlotWorker") -> None:
        object.__setattr__(self, "_w", worker)

    def __getattr__(self, name):
        return getattr(self._w.bridge, name)

    def __setattr__(self, name, value):
        setattr(self._w.bridge, name, value)

    def _runtime_for(self, key):
        return self._w.bridge._runtime_for(self._w._local_key(key))

    def reanchor_lag_limit(self, key):
        return self._w.bridge.reanchor_lag_limit(self._w._local_key(key))


class _ControllerView:
    """The kit controller as the relay client sees it.

    The relay client speaks wire expert ids; the kit controller inside a slot
    worker holds only the slot's experts under local ids.  Everything that
    carries an expert id or an evidence identity across this boundary is
    translated here.  Anything else passes through.
    """

    def __init__(self, worker: "SlotWorker") -> None:
        object.__setattr__(self, "_w", worker)

    def __getattr__(self, name):
        return getattr(self._w.controller, name)

    def __setattr__(self, name, value):
        setattr(self._w.controller, name, value)

    @property
    def composer_id(self) -> int:
        return int(self._w.slot)

    @property
    def world_size(self) -> int:
        return int(self._w.slots)

    @property
    def bridge(self):
        return self._w._bridge_view

    def receive_evidence(self, worker_id, artifact, **kw):
        return self._w._offer(worker_id, artifact, **kw)

    def evidence_ack_held_keys(self):
        w = self._w
        held = frozenset(w._l2g_ik.get(ik, ik) for ik in w.controller.evidence_ack_held_keys())
        if w.window is not None:
            # Rows waiting for their expert's window are held as much as rows in the kit's inbox.
            held = held | w.window.held_idents()
        return held

    def forget_evidence_ack_inflight(self, still_pending):
        w = self._w
        pending = list(still_pending)
        w.controller.forget_evidence_ack_inflight({w._g2l_ik.get(ik, ik) for ik in pending})
        w._prune_id_maps(pending)

    def schedule_repair_keyframe(self, key):
        try:
            return self._w.controller.schedule_repair_keyframe(self._w._local_key(key))
        except KeyError:
            return False

    def owns_evidence_key(self, key) -> bool:
        try:
            self._w._local_key(key)
            return True
        except Exception:  # noqa: BLE001
            return False


class _MeshView:
    """The relay client as the kit controller sees it: acknowledgement
    releases named by local ids are translated to wire ids."""

    def __init__(self, worker: "SlotWorker") -> None:
        object.__setattr__(self, "_w", worker)

    def __getattr__(self, name):
        return getattr(self._w.mesh, name)

    def __setattr__(self, name, value):
        setattr(self._w.mesh, name, value)

    def release_evidence_ack(self, wire_keys, *, through_base_version=None, through_sequence=None, idempotency_keys=None):
        w = self._w
        keys = [wire_keys] if isinstance(wire_keys, str) else list(wire_keys)
        return w.mesh.release_evidence_ack(
            [w._wire_key_str(k) for k in keys],
            through_base_version=through_base_version, through_sequence=through_sequence,
            idempotency_keys=None if idempotency_keys is None else [w._l2g_ik.get(str(i), str(i)) for i in idempotency_keys],
        )


# -------------------------------------------------------------- slot worker

# A slot worker's merge unless --merge says otherwise: the one-contributor-at-a-time merge.  It gives
# the kit's bits (tests/runtime/test_expert_owner_host_merge.py: 72 inputs x 3 chunk settings, two slot
# workers; at launch shape the same checksums fold by fold) for less than half the memory at 32
# contributors and about a tenth less processor time (an unpublished measurement).  This is the owner
# host's own entry, which exists only under the sealed owner-host profile: the kit's fold is untouched.
DEFAULT_MERGE = "stream"
# Where a slot worker keeps its experts' masters and codes (mesh/runtime/expert_owner_host_paged.py).
DEFAULT_BANK_MEMORY = "mapped"
# Places in an expert's mapped file of contributor rows: the kit keeps 256 rows an expert and stores a
# fold's rows (the contributor cap, 32 in the scale profile) before it forgets the oldest.
_ANCHOR_ROW_PLACES = 256 + 96
# The C allocator's settings for a slot worker process.  A fold allocates and frees buffers of 59 to
# 117 MB many times; by default the allocator maps and unmaps each one, and on the x86_64 Linux host
# of the measurements HALF of a fold's processor time was the kernel's (page faults): 15.5 to 17.5
# processor seconds per fold of 13 contributors, 7.8 to 8.3 with these settings, the same checksums
# (an unpublished measurement).  The price: a worker keeps its high-water memory.
SLOT_WORKER_ALLOCATOR = (
    "glibc.malloc.mmap_threshold=4294967296:glibc.malloc.trim_threshold=17179869184:glibc.malloc.top_pad=536870912"
)


def slot_worker_env(base_env: Mapping[str, str], *, allocator: str = "keep", platform: str = sys.platform) -> dict[str, str]:
    """The environment a host gives its slot workers: the host's own, plus the allocator settings
    on Linux unless the operator set them or chose ``--allocator default``.  Results do not depend on it."""
    env = dict(base_env)
    if str(allocator) == "keep" and str(platform).startswith("linux") and not env.get("GLIBC_TUNABLES"):
        env["GLIBC_TUNABLES"] = SLOT_WORKER_ALLOCATOR
    return env


# Sealed in the expert profile's environment map: the number of threads every holder of a slot folds with.
SEALED_FOLD_THREADS = "MESH_EVL_OWNER_HOST_FOLD_THREADS"


class SlotWorker:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.slot = int(args.slot)
        self.term = int(args.term)
        self.stop = threading.Event()
        self.parent_pid = os.getppid()
        self.state_dir = Path(args.state_dir) / f"slot_{self.slot:04d}"
        self.work_dir = Path(args.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.work_dir / f"slot_{self.slot:04d}.status.json"
        self.folds: list[dict[str, Any]] = []
        self.rekeys: list[dict[str, Any]] = []
        self.publishes: list[dict[str, Any]] = []
        self.evidence_admitted = 0
        self.unchanged_digest_versions = 0
        self._last_checksum: dict[str, str] = {}
        self.replayed_folds = 0
        self.replay_s = 0.0
        self.phase = "starting"
        self.fenced = ""
        self.t_start = time.time()
        self._replaying = False
        self._journalled_ik: set[str] = set()
        self._replay_artifacts: dict[str, Any] = {}
        # Checkpoints.
        self._dirty: set[tuple[int, int]] = set()          # (layer, wire expert) moved since the last checkpoint
        self._last_journalled: dict[str, int] = {}          # wire_key -> newest journalled version
        self._recent_folded: dict[str, list[list[str]]] = {}  # wire_key -> evidence ids of its last few folds
        self._folds_since_ckpt = 0
        self._last_ckpt_mono = time.monotonic()
        self._own_entry_log: list[tuple[str, int]] = []     # (wire_key, version) of this term's entries, in order
        self._own_entry_base = 0                             # number of this term's entries before that list
        self._tail: list[dict[str, Any]] | None = None
        self._used_override: dict[int, int] = {}
        self.restored: dict[str, Any] = {}
        self.duplicates_of_folded_rows = 0
        self.checkpoint_log: list[dict[str, Any]] = []
        # Fold windows (mesh/runtime/expert_owner_host_queue.py): None unless the profile seals one.
        self.window = None
        self._window_in_flight: dict[str, tuple[Any, frozenset[str]]] = {}
        self._window_max_in_flight = 2
        self.window_rows_not_admitted_by_the_kit = 0
        # Replication of the slot's state to standby hosts (expert_owner_host_replica.py): None unless sealed.
        self.replica_policy = None
        self.replicator = None
        self._replica_inherited: list[bytes] = []
        self.replica_waits: list[dict[str, Any]] = []

    # -- construction -----------------------------------------------------
    def build(self) -> None:
        import torch

        from mesh.control.client import EtcdControlStore
        from mesh.model.federated_relora import (
            FederatedReLoRAAdamW,
            FederatedReLoRAConfig,
            FederatedReLoRACoordinator,
            FederatedReLoRALayerRuntime,
        )
        from mesh.model.federated_relora_async import FederatedReLoRAAsyncBridge
        from mesh.model.federated_relora_controller import (
            FederatedReLoRAAsyncController,
            FederatedReLoRAControllerConfig,
        )
        from mesh.model.moe_offload import OffloadedExpertState
        from mesh.runtime import expert_owner_hosts as OH
        from mesh.runtime.expert_owner_hosts import _load_run_object
        from mesh.runtime.legacy_expert_profile import (
            apply_expert_lane_env,
            extract_sealed_expert_lane_config,
        )

        args = self.args
        # Ownership here comes from the sealed slot count alone.
        for name in ("MESH_FEDERATED_RELORA_OWNER_MODULUS",):
            os.environ.pop(name, None)
        self.ro = _load_run_object(
            Path(args.run_object),
            root_pub_path=str(getattr(args, "root_pub", "") or ""),
            trust_root_sha256=str(getattr(args, "trust_root_sha256", "") or ""),
            work_dir=(getattr(args, "cluster_dir", "") or None),
            where="expert_owner_host:slot",
        )
        OH.configure_tls_from_run_object(
            self.ro,
            work_dir=(getattr(args, "cluster_dir", "") or None),
            run_object_path=Path(args.run_object),
        )
        self.run_id = str(self.ro["run_id"])
        pol = OH.owner_hosting_policy(self.ro)
        if pol is None:
            raise SystemExit("the sealed expert profile does not select trusted owner hosts")
        if not pol.defer_evidence_ack:
            raise SystemExit("trusted owner hosts need deferred acknowledgement sealed on")
        self.policy = pol
        self.slots = int(pol.owner_host_slots)
        # The kit's own way of applying the non-scale profile values it reads
        # from the process environment (same as the node's expert adapter).
        elc = extract_sealed_expert_lane_config(self.ro)
        self.elc = elc or {}
        if elc is not None:
            apply_expert_lane_env(elc)
        # The kit's chunk setting changes the order of a fold's additions and
        # with it, rarely, a parameter (tests/runtime/test_expert_owner_host_check_sum_order.py).
        # Every holder of a slot must fold alike: only the sealed value counts,
        # never one left in a host's environment.
        if "MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK" not in ((elc or {}).get("env") or {}):
            os.environ.pop("MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK", None)
        os.environ["MESH_EVL"] = "1"
        self.seed = load_or_create_host_seed(Path(args.host_key_dir))
        from nacl.signing import SigningKey

        self.pubkey = bytes(SigningKey(self.seed).verify_key)
        self.store = EtcdControlStore([e for e in str(args.etcd).split(",") if e])
        from mesh.control.client import follow_members_if_sealed
        follow_members_if_sealed(self.store, self.ro)
        self.map_view = OH.OwnerHostMapView(self.store, self.ro, slots=self.slots, max_age_s=0.5)
        self._OH = OH
        from mesh.runtime import expert_owner_host_replica as _replica

        try:
            self.replica_policy = _replica.sealed_replica_policy(self.elc.get("env") or {})
        except ValueError as exc:
            raise SystemExit(f"sealed owner state replication refused: {exc}") from None
        if self.replica_policy is not None and not getattr(self, "_compacting", False):
            # This host's directory is a copy unless it was the slot's last holder: it may be used
            # only if the slot's mark says it has every fold that was published.
            why, inherited = _replica.successor_gate(
                self.store, run_id=self.run_id, slot=self.slot, term=self.term, pubkey=self.pubkey)
            if why:
                self._refuse_slot(f"REFUSED_STALE_OWNER_STATE: {why}")
            self._replica_inherited = inherited

        shape = slot_shape(self.ro)
        self.shape = shape
        n_layers, n_experts = shape["layers"], shape["experts"]
        inter, d_in, rank = shape["inter"], shape["d_in"], shape["rank"]
        self.owned = [e for e in range(n_experts) if e % self.slots == self.slot]
        if not self.owned:
            raise SystemExit(f"slot {self.slot} holds no expert at {n_experts} experts per layer")
        env = self.elc.get("env") or {}
        # The kit's scale update (every 8th version of an expert) sums one share per fold thread for a
        # matrix of 32,768 elements or more: two holders of a slot that fold with different thread
        # counts hold different parameters after it (tests/runtime/test_expert_owner_host_check_differential.py).
        # When the profile seals the count, that count is used and --threads is not.
        self.fold_threads = max(1, int(args.threads))
        sealed_threads = str(env.get(SEALED_FOLD_THREADS, "") or "").strip()
        if sealed_threads:
            self.fold_threads = max(1, int(sealed_threads))
            if self.fold_threads != max(1, int(args.threads)):
                print(f"[slot {self.slot}] folding with the sealed {self.fold_threads} threads, not --threads {args.threads}", flush=True)
        torch.set_num_threads(self.fold_threads)
        # The first version of an expert: the run's sealed genesis bank, or (when the profile
        # seals none) the placeholder.  A sealed bank is mandatory: no silent fallback.
        from mesh.runtime import expert_owner_host_genesis as _genesis

        sealed_genesis = _genesis.sealed_digest(self.elc)
        bank_dir = str(getattr(args, "genesis_bank", "") or "")
        self.genesis_bank = None
        if sealed_genesis or bank_dir:
            if not bank_dir:
                raise SystemExit("the sealed expert profile names a genesis bank: start the owner host with --genesis-bank")
            try:
                self.genesis_bank = _genesis.GenesisBank(Path(bank_dir), sealed=sealed_genesis, shape=shape)
            except _genesis.GenesisBankError as exc:
                raise SystemExit(f"genesis bank refused: {exc}") from None
        self.genesis_source = "sealed bank" if self.genesis_bank is not None else "placeholder"
        # The adapter product scale (W + s * B A) a learner's rows were trained under.  A slot that folds
        # them under another scale writes other experts than the learners trained, and its inbox drops
        # every row whose scaling convention is not its own (evidence_scaling_mismatch_drops).  The
        # learners take rank, alpha and the convention from the recipe the run's genesis export sealed;
        # the sealed genesis bank, written by that export, records the same three values, and a slot
        # that is given the bank takes them from it.  Without a bank (no real learner's recipe is
        # known to the slot) they come from the sealed expert profile's map as before.
        self.adapter_alpha = float(env.get("MESH_FEDERATED_RELORA_ALPHA", "4.0") or 4.0)
        self.adapter_scaling = str(env.get("MESH_FEDERATED_RELORA_ADAPTER_SCALING", "rslora"))
        self.adapter_source = "sealed expert profile"
        bank_adapter = getattr(self.genesis_bank, "adapter", None)
        if bank_adapter is not None:
            if int(bank_adapter["rank"]) != int(rank):
                raise SystemExit(f"genesis bank refused: its adapter rank {bank_adapter['rank']} is not the sealed shape's {rank}")
            self.adapter_alpha = float(bank_adapter["alpha"])
            self.adapter_scaling = str(bank_adapter["scaling"])
            self.adapter_source = "sealed bank"
        relora_cfg = FederatedReLoRAConfig(
            rank=rank,
            alpha=self.adapter_alpha,
            merge_rule="fleet_average",
            merge_weighting=str(env.get("MESH_FEDERATED_RELORA_MERGE_WEIGHTING", "sqrt_assignment")),
            adapter_scaling=self.adapter_scaling,
            persistent_heads=True,
            factor_wire_format=str(pol.evidence_codec),
            factor_wire_semantics=str(pol.evidence_semantics),
            scale_policy="macro_ema",
            scale_update_every=8,
            scale_ema=0.9,
        )
        # The kit's runtime keeps code banks, adapters and optimizer state for
        # EVERY expert id of a layer (a trainer needs them all for its forward
        # pass).  A dedicated owner needs only its slot's experts: at launch
        # shape the full banks alone are tens of GiB per process.  So the
        # worker's runtime is built over the slot's experts only, numbered
        # 0..n-1 inside the worker ("local"), and the expert id is translated
        # at the wire boundary (evidence in, versions out, acknowledgements).
        # Local expert j of this slot is expert  slot + j * slots  on the wire.
        n_local = len(self.owned)
        self.n_local = n_local
        # The newest usable checkpoint of this slot, if any: the state is built
        # from it and only the journal entries after it are replayed.
        self.journal = FoldJournal(self.state_dir, self.term)
        self.ckpt = SlotCheckpointStore(self.state_dir, term=self.term, slot=self.slot, run_id=self.run_id)
        manifest = self._choose_checkpoint()
        restored_rows = dict((manifest or {}).get("experts") or {})
        restore_later: list[tuple[int, int, dict[str, Any]]] = []
        self.runtimes = []
        # Where the masters and codes of the slot's experts live (expert_owner_host_paged.py): in
        # mapped files of the work directory, released after every fold (the default), or in the
        # process's own memory as before (--bank-memory resident).  The same tensors either way:
        # no fold result and no published byte depends on it.
        self.bank_memory = str(getattr(args, "bank_memory", DEFAULT_BANK_MEMORY) or DEFAULT_BANK_MEMORY)
        if self.bank_memory not in ("mapped", "resident"):
            raise SystemExit(f"--bank-memory must be mapped or resident, got {self.bank_memory!r}")
        self.mapped_bank = None
        if self.bank_memory == "mapped":
            from mesh.runtime import expert_owner_host_paged as _paged

            self.mapped_bank = _paged.MappedBank(self.work_dir / f"slot_{self.slot:04d}.bank")
        for layer in range(n_layers):
            if self.mapped_bank is not None:
                t_up = self.mapped_bank.tensor(f"layer{layer}.codes_up", (n_local, inter, d_in), torch.int8)
                t_dn = self.mapped_bank.tensor(f"layer{layer}.codes_dn", (n_local, d_in, inter), torch.int8)
                masters_up = self.mapped_bank.masters(f"layer{layer}.master_up", (inter, d_in))
                masters_dn = self.mapped_bank.masters(f"layer{layer}.master_dn", (d_in, inter))
            else:
                t_up = torch.zeros((n_local, inter, d_in), dtype=torch.int8)
                t_dn = torch.zeros((n_local, d_in, inter), dtype=torch.int8)
                masters_up, masters_dn = {}, {}
            a_up = torch.full((n_local,), 0.125, dtype=torch.float32)
            a_dn = torch.full((n_local,), 0.125, dtype=torch.float32)
            for j, e in enumerate(self.owned):
                row = restored_rows.get(f"moe{layer}.expert{e}")
                if row is not None:
                    st = self.ckpt.load_expert(row)
                    if (
                        int(st["layer"]) != layer or int(st["expert"]) != e or int(st["version"]) != int(row["version"])
                        or tuple(st["codes_up"].shape) != (inter, d_in) or tuple(st["codes_dn"].shape) != (d_in, inter)
                    ):
                        raise SystemExit(f"checkpoint file {row['file']} is not the expert its manifest names")
                    t_up[j] = st.pop("codes_up")
                    t_dn[j] = st.pop("codes_dn")
                    a_up[j] = float(st["alpha_up"])
                    a_dn[j] = float(st["alpha_dn"])
                    masters_up[j] = st.pop("master_up").to(torch.float32)
                    masters_dn[j] = st.pop("master_dn").to(torch.float32)
                    restore_later.append((layer, j, st))
                    continue
                if self.genesis_bank is not None:
                    try:
                        up, dn, g_up, g_dn = self.genesis_bank.load(layer, e)
                    except _genesis.GenesisBankError as exc:
                        raise SystemExit(f"genesis bank refused: {exc}") from None
                    a_up[j] = g_up
                    a_dn[j] = g_dn
                    t_up[j] = up
                    t_dn[j] = dn
                    # The master of a first version is its code times its scale (as the genesis export makes it).
                    masters_up[j] = up.to(torch.float32) * a_up[j]
                    masters_dn[j] = dn.to(torch.float32) * a_dn[j]
                    continue
                up, dn = deterministic_genesis_codes(layer, e, inter, d_in)
                t_up[j] = up
                t_dn[j] = dn
                masters_up[j] = up.to(torch.float32) * 0.125
                masters_dn[j] = dn.to(torch.float32) * 0.125
            bank = OffloadedExpertState(
                layer_key=f"moe{layer}", expert_ids=list(range(n_local)), n_routed_experts=n_local,
                t_up=t_up, t_dn=t_dn, a_up=a_up, a_dn=a_dn,
                masters_up=masters_up, masters_dn=masters_dn,
                train_wgrads=False, owned_lids=set(range(n_local)), need_step_buffers=False,
            )
            if self.mapped_bank is not None:
                # The bank's staging copy of one expert's codes (two matrices a layer) is written only
                # on its way to a graphics processor, which a slot worker does not have: not held.
                if bank.device.type == "cpu":
                    bank.upload_up = torch.empty(0, dtype=torch.int8)
                    bank.upload_dn = torch.empty(0, dtype=torch.int8)
                self.mapped_bank.release()
            self.runtimes.append(FederatedReLoRALayerRuntime(
                state=bank, layer_ordinal=layer, composer_id=0, world_size=1, config=relora_cfg,
            ))
        # Versions, before anything of the kit reads them: the kit then starts
        # at the checkpointed versions exactly as it starts at the first one.
        for layer, j, st in restore_later:
            self.runtimes[layer].base_versions[j] = int(st["version"])
            self.runtimes[layer].scale_versions[j] = int(st["scale_version"])
            for name, value in (st.get("runtime") or {}).items():
                if name in _RUNTIME_PER_EXPERT and isinstance(getattr(self.runtimes[layer], name, None), torch.Tensor):
                    getattr(self.runtimes[layer], name)[j] = value
        coordinator = FederatedReLoRACoordinator(
            self.runtimes, FederatedReLoRAAdamW(self.runtimes, relora_cfg), composer_id=0, world_size=1,
        )
        from mesh.runtime import expert_owner_host_merge as _merge

        self.fold_lean = str(env.get(_merge.SEALED_FOLD_LEAN, "") or "").strip() == "1"
        # Sealed fixed-order fold arithmetic (expert_owner_host_merge.SEALED_FOLD_ARITH): the clip norms and
        # the scale mean do not depend on the library build, its version or the fold's thread count.
        sealed_arith = str(env.get(_merge.SEALED_FOLD_ARITH, "") or "").strip()
        if sealed_arith not in ("", "1"):
            raise SystemExit(f"{_merge.SEALED_FOLD_ARITH} must be 1 when sealed, got {sealed_arith!r}")
        self.fold_arithmetic = 1 if sealed_arith == "1" else 0
        if self.fold_arithmetic and not self.fold_lean:
            raise SystemExit(f"{_merge.SEALED_FOLD_ARITH}=1 needs {_merge.SEALED_FOLD_LEAN}=1 in the sealed expert profile")
        if self.fold_lean or str(getattr(args, "merge", DEFAULT_MERGE)) == "stream":
            # The same merge, bit for bit, one contributor at a time (far less memory per fold); under
            # the sealed lean fold every product is built once and the fold's diagnostics are not computed.
            _merge.install(coordinator, lean=self.fold_lean, arithmetic=self.fold_arithmetic)
        if self.mapped_bank is not None:
            # The kit keeps, for every expert, the last row of each contributor (up to 256 of them, 1.1 MiB
            # a row at launch shape): with a mapped bank those tables are files too (the same ordered
            # mapping, made here before the kit would make its own).
            store = getattr(coordinator, "sparse_owner_factor_anchors", None)
            if store is None:
                store = coordinator.sparse_owner_factor_anchors = {}
            for layer in range(n_layers):
                for j in range(n_local):
                    store[(layer, j)] = self.mapped_bank.rows(
                        f"layer{layer}.rows.{j}", int(coordinator.factor_width), torch.bfloat16, _ANCHOR_ROW_PLACES)
        if restore_later:
            import collections as _collections

            store = getattr(coordinator, "sparse_owner_factor_anchors", None)
            if store is None:
                store = coordinator.sparse_owner_factor_anchors = {}
            for layer, j, st in restore_later:
                if st["anchors"]:
                    table = store.get((layer, j))
                    if table is None:
                        table = store[(layer, j)] = _collections.OrderedDict()
                    for c, row in st["anchors"]:               # in the kit's order: oldest first
                        table[int(c)] = row
            coordinator.total_folds = int((manifest or {}).get("total_folds", 0))
        import dataclasses as _dc

        # The cohort rule hashes the expert id: it is applied here, on the
        # wire id, before a row reaches the kit's inbox (see _offer).
        kit_policy = _dc.replace(pol, owner_verify_cohort=False)
        self.bridge = FederatedReLoRAAsyncBridge(
            coordinator, run_id=self.run_id, membership_epoch=0, expert_lane_policy=kit_policy,
        )
        from mesh.runtime.async_expert_state import ExpertStateKey as _Key

        # A sealed learner census (mesh/runtime/expert_census.py): the cohort of a row is drawn from
        # the validators' signed count of live learners, and widens while a version stands.
        from mesh.runtime import expert_census as _EC

        self.census_rule = _EC.census_policy(pol)
        self.census_view = _EC.CensusView(self.store, self.ro) if self.census_rule is not None else None
        self.cohort_book = _EC.SlotCohortBook(self.census_rule) if self.census_rule is not None else None
        self._row_census: dict[str, int] = {}
        self.census_rows_admitted_by_widen: dict[int, int] = {}
        for layer, j, st in restore_later:
            wk = f"moe{layer}.expert{self.owned[j]}"
            if self.cohort_book is not None:
                for _v, _e in (st.get("cohort_start_epochs") or {}).items():
                    self.cohort_book.note_version(wk, int(_v), int(_e))
            self._restore_kit_bridge_state(layer, j, st.get("bridge") or {})
            self.step = max(int(getattr(self, "step", 1) or 1), int(st.get("step", 1)))
            self._recent_folded[wk] = [list(ids) for ids in (st.get("recent_folded") or [])]
            self._last_journalled[wk] = int(st["version"])
        self._restore_later = restore_later
        self._l2g_ik: dict[str, str] = {}
        self._g2l_ik: dict[str, str] = {}
        self._raw_by_local_ik: dict[str, bytes] = {}
        self.non_cohort_refused = 0
        quorum = max(1, int(str(env.get("MESH_EVL_OWNER_HOST_QUORUM", "1") or "1")))
        n_owned_keys = n_layers * len(self.owned)
        # A sealed fold window: rows wait in the slot's queue and an expert's rows reach the kit
        # together when its window closes.  The kit then folds what it is handed (its own count
        # rule is satisfied by one row): the window decides the batch, not the count.
        from mesh.runtime import expert_owner_host_queue as _queue

        try:
            window_policy = _queue.sealed_window_policy(
                env, contributor_cap=int(getattr(pol, "owner_max_contributors", 0) or 0),
            )
        except ValueError as exc:
            raise SystemExit(f"sealed fold window refused: {exc}") from None
        if window_policy is not None:
            self.window_clock = None
            if int(getattr(window_policy, "window_tokens", 0) or 0) > 0:
                # windows on the fleet's token clock (the control store's committed grant counters)
                self.window_clock = _queue.FleetTokenWindowClock(
                    self.store, self.ro, window_tokens=int(window_policy.window_tokens),
                    window_s=float(window_policy.window_s))
                self.window = _queue.ExpertWindowQueue(window_policy, now=self.window_clock)
            else:
                self.window = _queue.ExpertWindowQueue(window_policy)
            self._window_max_in_flight = max(2, int(getattr(args, "folds_per_pass", 0) or 0))
            quorum = 1
        ctrl_cfg = FederatedReLoRAControllerConfig(
            evidence_bytes_per_step=int(self.elc.get("evidence_bytes_per_step", 64 * 1024 * 1024)),
            state_bytes_per_step=max(int(self.elc.get("state_bytes_per_step", 128 * 1024 * 1024)), 256 * 1024 * 1024),
            activation_delay_steps=int(self.elc.get("activation_delay_steps", 1)),
            evidence_quorum=quorum,
            # How many experts one pass may fold before the worker gets control back (to
            # advance its step, checkpoint what has settled, write its status).  The earlier
            # value (every ready expert of the slot) made a pass last minutes at launch shape.
            max_owner_folds_per_poll=(
                max(1, int(getattr(args, "folds_per_pass", 0) or 0)) if int(getattr(args, "folds_per_pass", 0) or 0) > 0
                else max(16, n_owned_keys)
            ),
            # One publisher: two could deliver versions n+1 and n of one
            # expert out of order, which the relay answers with a gap and the
            # kit repairs with an extra keyframe version.
            max_publish_workers=1,
        )
        self.controller = FederatedReLoRAAsyncController(
            self.bridge, config=ctrl_cfg,
            send_evidence=self._send_evidence, send_state=self._send_state,
            expert_lane_policy=kit_policy,
        )
        # A dedicated owner has no local training step: it captures nothing of its own.
        self.controller._capture_due = lambda *a, **k: None
        self.controller._capture_due_batched = lambda *a, **k: None
        self.mesh = None
        self.conn = None
        self.step = max(1, int(getattr(self, "step", 1) or 1))
        self._orig_commit = self.bridge.commit_evidence_cohort
        self.bridge.commit_evidence_cohort = self._journaled_commit
        self._orig_encode_keyframe = self.bridge.encode_keyframe
        self.bridge.encode_keyframe = self._journaled_keyframe
        # What was restored must be what the manifest says, by the kit's own checksum.
        for layer, j, st in self._restore_later:
            e = self.owned[j]
            got = self._state(layer, e)
            if int(got.base_version) != int(st["version"]) or str(got.checksum) != str(st["checksum"]):
                raise SystemExit(
                    f"checkpoint of moe{layer}.expert{e} does not restore: version {int(got.base_version)} "
                    f"checksum {got.checksum} != recorded v{st['version']} {st['checksum']}"
                )
        self._restore_later = []
        self.release_bank_memory()

    def _refuse_slot(self, why: str) -> None:
        """This host must not serve the slot from what it has: say so, wait (the host process starts the
        worker again when it exits) and end.  Nothing was built and nothing is published."""
        self.phase = "refused"
        self.fenced = str(why)
        print(f"[slot {self.slot} term {self.term}] {why}", flush=True)
        try:
            _write_json_atomic(self.status_path, {
                "slot": self.slot, "term": self.term, "pid": os.getpid(), "phase": "refused", "fenced": self.fenced,
                "host_pubkey": self.pubkey.hex() if hasattr(self, "pubkey") else "", "ts": time.time(), "final": True,
            })
        except OSError:
            pass
        self.stop.wait(float(getattr(self.args, "refused_wait_s", 10.0) or 0.0))
        raise SystemExit(4)

    def _journal_delete_rule(self):
        """None, or under --journal-history verified the further condition for deleting a journal file the
        own checkpoint covers: every entry in it is at or below the version the independent check has
        verified for its expert (mesh/runtime/expert_owner_host_verified.py), and, on a holder, every
        standby of the slot's in-sync set has compacted past it."""
        if str(getattr(self.args, "journal_history", "drop")) != "verified":
            return None
        from mesh.runtime import expert_owner_host_verified as _V

        verified = _V.read_verified(self.store, self.ro, self.slot)
        standbys = None
        if self.replicator is not None:
            standbys = self.replicator.in_sync_standby_versions()
            if standbys is None:
                return lambda _p: False
        cache = self.__dict__.setdefault("_journal_file_versions", {})

        def allow(path) -> bool:
            key = (path.name, path.stat().st_size)
            if key not in cache:
                cache[key] = _V.file_max_versions(path)
            fv = cache[key]
            return _V.all_at_or_below(fv, verified) and all(_V.all_at_or_below(fv, sv) for sv in (standbys or []))

        return allow

    def _journal_keep_bytes(self) -> int:
        """Covered journal files a holder keeps for its standbys (only when the sealed setting sends
        journal records alone, and not when this process is a standby's compaction)."""
        pol = self.replica_policy
        if pol is None or int(pol.ckpt_every) != 0 or getattr(self, "_compacting", False):
            return 0
        return max(0, int(getattr(self.args, "replica_journal_keep_mb", 2048) or 0)) << 20

    def _journal_state(self) -> dict[int, tuple[int, int]]:
        files = self.journal._files()
        counted = dict(self.journal._used)
        counted[self.term] = int(self.journal._own_entries)
        return {int(t): (int(files[t][0][0]) if files.get(t) else int(n), int(n)) for t, n in counted.items()}

    def compact(self) -> int:
        """A STANDBY's host brings its copy of a slot forward: build the slot from the copy's newest
        checkpoint, replay the journal records received since (each replayed fold must give the version
        and checksum the holder recorded), write a checkpoint of the result and delete the journal files
        it covers.  No relay, no mark, no publication, nothing appended to any journal."""
        from mesh.runtime import expert_owner_host_replica as _replica

        self._compacting = True
        t0 = time.monotonic()
        doc: dict[str, Any] = {"slot": self.slot, "term": self.term, "pid": os.getpid(), "started_ts": time.time()}
        status = self.work_dir / f"compact_slot_{self.slot:04d}.status.json"
        lock = _replica.try_compact_lock(self.state_dir)
        if lock is None:
            doc.update(phase="busy", ts=time.time())
            _write_json_atomic(status, doc)
            print(f"[compact slot {self.slot}] the slot's holder is sending a copy: not now", flush=True)
            return 0
        try:
            self.build()
            build_s = time.monotonic() - t0
            self.replay_journal()
            info = None
            if self.replayed_folds:
                if self._dirty and not self._settled():
                    self.settle(max_wait_s=30.0)
                info = self.checkpoint_on_taking_the_slot()
            mem = proc_status_bytes()
            doc.update(phase="compacted", ts=time.time(), build_s=round(build_s, 3), replay_s=round(self.replay_s, 3),
                       niceness=os.nice(0), bank_memory=str(getattr(self, "bank_memory", "")),
                       replayed_folds=int(self.replayed_folds), restored=self.restored, checkpoint=info,
                       total_s=round(time.monotonic() - t0, 3), cpu_s=round(time.process_time(), 3),
                       vm_hwm_bytes=mem["vm_hwm_bytes"], host_pubkey=self.pubkey.hex())
            _write_json_atomic(status, doc)
            print(f"[compact slot {self.slot} term {self.term}] replayed {self.replayed_folds} folds in "
                  f"{self.replay_s:.2f}s (build {build_s:.2f}s) checkpoint {info}", flush=True)
            return 0
        finally:
            lock.close()
            # The mapped bank of a compaction is scratch of this one pass (about 8 GiB of files at launch
            # shape): it is not left in the host's work directory between passes.
            bank = getattr(self, "mapped_bank", None)
            if bank is not None:
                try:
                    bank.close()
                except Exception:  # noqa: BLE001
                    pass
                import shutil as _shutil

                _shutil.rmtree(self.work_dir / f"slot_{self.slot:04d}.bank", ignore_errors=True)

    def _start_replication(self) -> None:
        from mesh.runtime import expert_owner_host_replica as _replica

        self.replicator = _replica.SlotReplicator(
            store=self.store, run_id=self.run_id, slot=self.slot, term=self.term, host_seed=self.seed,
            slot_dir=self.state_dir, policy=self.replica_policy, inherited_in_sync=self._replica_inherited,
            coverage_fn=self._coverage_with, entries_fn=lambda: int(self.journal._own_entries),
            journal_state_fn=self._journal_state,
            keep_journal_history=str(getattr(self.args, "journal_history", "drop")) in ("keep", "verified"),
            seed_queue_dir=(str(getattr(self.args, "replica_seed_queue", "") or "") or None),
            last_fold_fn=lambda: float(self.folds[-1]["ts"]) if self.folds else 0.0,
        )
        self.journal.on_record = self.replicator.journal_record
        try:
            self.replicator.start()          # this term's first mark, before anything is published at it
        except _replica.ReplicaError as exc:
            self._refuse_slot(f"REFUSED_STALE_OWNER_STATE: {exc}")

    def _replica_wait(self) -> None:
        """Before a publication: the standbys of the in-sync set have every journal record."""
        if self.replicator is None:
            return
        from mesh.runtime import expert_owner_host_replica as _replica

        try:
            res = self.replicator.wait_durable()
        except _replica.ReplicaError as exc:
            self.fenced = f"a later holder's mark exists: {exc}"
            self.stop.set()
            raise RuntimeError("this host no longer holds the slot") from None
        res["ts"] = round(time.time(), 3)
        self.replica_waits.append(res)
        del self.replica_waits[:-2000]

    def release_bank_memory(self) -> int:
        """Hand the mapped masters and codes back to the kernel (after a fold, a checkpoint, a status
        read).  Safe at any time, from any thread; nothing when the bank is resident."""
        if self.mapped_bank is None:
            return 0
        return self.mapped_bank.release()

    # -- checkpoints ---------------------------------------------------------
    def _choose_checkpoint(self) -> dict[str, Any] | None:
        """Pick the newest checkpoint the journal agrees with, and work out
        which journal entries come after it."""
        by_term = self.journal.read_by_term()
        limits = dict(self.journal.counted)
        firsts = {t: min(first, limits[t]) for t, (first, _entries) in by_term.items()}

        def usable(cov: dict[int, int]) -> bool:
            for t, n in cov.items():
                if t in limits:
                    # Not beyond what counts (a deposed holder's late entries), not before what is left on disk.
                    if n > limits[t] or n < firsts[t] or (n < limits[t] and by_term[t][0] > n):
                        return False
                elif n != self.journal._used.get(t, n):
                    return False
            # Every term with entries the checkpoint does not mention must still be whole on disk.
            return all(firsts[t] == 0 for t in limits if t not in cov)

        manifest = self.ckpt.choose(usable)
        cov = {int(t): int(n) for t, n in ((manifest or {}).get("coverage") or {}).items()}
        if manifest is None and any(f > 0 for f in firsts.values()):
            raise SystemExit(
                f"slot {self.slot}: the journal no longer starts at the first version and no usable checkpoint covers it"
            )
        # What to replay: every entry still on disk that makes a version newer than the checkpoint
        # holds of that expert.  (A checkpoint is written expert by expert as each one settles, so
        # an entry before the covered position can belong to an expert the checkpoint has older.)
        have = {wk: int(row["version"]) for wk, row in ((manifest or {}).get("experts") or {}).items()}
        tail: list[dict[str, Any]] = []
        for t in sorted(by_term):
            _first, entries = by_term[t]
            tail.extend(e for e in entries if int(e["new_version"]) > have.get(str(e["wire_key"]), 0))
        self._tail = tail
        if manifest is not None:
            self.ckpt.experts = dict(manifest.get("experts") or {})
            self.ckpt.seq = int(manifest["seq"]) if int(manifest["term"]) == self.term else 0
            self.restored = {
                "term": int(manifest["term"]), "seq": int(manifest["seq"]), "experts": len(manifest.get("experts") or {}),
                "coverage": {str(t): n for t, n in sorted(cov.items())}, "journal_entries_after_it": len(tail),
                "signed_by": bytes(manifest["host_pubkey"]).hex(),
            }
        return manifest

    def _settled_experts(self) -> list[tuple[int, int]]:
        """The changed experts whose newest journalled version is live: nothing of theirs is
        between a fold and its activation.  Only those can be checkpointed."""
        out = []
        for layer, e in sorted(self._dirty):
            wk = f"moe{layer}.expert{e}"
            try:
                if self._live_version(layer, e) != int(self._last_journalled.get(wk, -1)):
                    continue
                if self.bridge.fold_in_progress(self._local_key_of(layer, e)):
                    continue
            except Exception:  # noqa: BLE001
                continue
            out.append((layer, e))
        return out

    def _live_version(self, layer: int, expert: int) -> int:
        """The version of a wire expert id that is live, read from the runtime's own counter.
        (``_state`` gathers the expert's whole code bank, 29 MB at launch shape, to return the same
        number: asked for every changed expert on every pass of the main loop, that kept a slot's
        main thread busy between folds.)"""
        return int(self.runtimes[int(layer)].base_versions[(int(expert) - self.slot) // self.slots])

    def _settled(self) -> bool:
        return len(self._settled_experts()) == len(self._dirty)

    def settle(self, *, max_wait_s: float = 5.0) -> bool:
        """Bring the versions just folded live without starting another fold: advance the
        step and run only the kit's publish and activation phases (the two phases a full
        pass runs before its fold phase).  A full pass would fold the next ready expert
        first, which at launch shape takes 15 to 30 s; then a fold would wait several
        passes for its activation, and a checkpoint several folds behind it.  The publish
        runs on the kit's publisher thread (a version of 6 MB takes a few hundred
        milliseconds to reach the relay), so this waits for it, up to ``max_wait_s``."""
        deadline = time.monotonic() + max(0.0, float(max_wait_s))
        # The step is the kit's clock: a row's fold deadline is counted in steps.  Waiting here
        # for a publish must not run that clock at twenty steps a second (it did: a row then
        # reached its deadline within a second or two and was folded alone, one version per
        # row).  One step lets the fold just made activate; after that one a second.
        next_step = time.monotonic()
        while True:
            if not self._dirty or self._settled():
                return True
            if time.monotonic() >= deadline or self.stop.is_set():
                return False
            if time.monotonic() >= next_step:
                self.step += 1
                next_step = time.monotonic() + 1.0
            try:
                self.controller._flush_state_batches(completed_step=self.step)
                self.controller._poll_state_publisher(self.step)
                self.controller._activate_ready_state(self.step)
            except Exception as exc:  # noqa: BLE001 - the next full pass does the same work
                print(f"[slot {self.slot}] settle step failed: {exc!r}", flush=True)
                return False
            if self._dirty and not self._settled():
                time.sleep(0.05)

    def _idle_step_period(self, seconds_serving: float) -> float:
        """Seconds between two steps of the kit's clock while no fold is made.  Ordinarily 5.  A holder
        that took a slot over (term above 1) counts one a second for its first minute: the rows that
        waited in the mailbox through the takeover are often fewer than the quorum, and the kit folds
        them only at their deadline, which is counted in these steps (28 to 53 s after the new holder
        was serving in an unpublished measurement and launch_takeover_r3b_replay_834ad24)."""
        fast_for = float(getattr(self.args, "takeover_fast_clock_s", 60.0) or 0.0)
        return 1.0 if self.term > 1 and float(seconds_serving) < fast_for else 5.0

    def _checkpoints_on(self) -> bool:
        return (int(getattr(self.args, "checkpoint_every_folds", 0) or 0) > 0
                or float(getattr(self.args, "checkpoint_every_s", 0.0) or 0.0) > 0)

    def _settle_and_checkpoint(self) -> None:
        self.step += 1
        self.settle()
        try:
            ck = self.maybe_checkpoint()
            if ck is not None:
                print(f"[slot {self.slot}] checkpoint {ck}", flush=True)
        except Exception as exc:  # noqa: BLE001 - a failed checkpoint only lengthens a later takeover
            print(f"[slot {self.slot}] checkpoint failed: {exc!r}", flush=True)
            self._last_ckpt_mono = time.monotonic()

    def _coverage_with(self, versions: Mapping[str, int]) -> dict[int, int]:
        """How many journal entries of each term a checkpoint holding ``versions`` reflects:
        all of the earlier terms (they were replayed before this holder's first checkpoint),
        and of this term the longest run of entries from the start whose version the
        checkpoint has.  Journal files are deleted only up to there."""
        cov = dict(self.journal._used)
        n = 0
        for wk, version in self._own_entry_log:
            if int(versions.get(wk, 0)) < int(version):
                break
            n += 1
        cov[self.term] = int(self._own_entry_base) + n
        return cov

    def _local_key_of(self, layer: int, expert: int):
        from mesh.runtime.async_expert_state import ExpertStateKey

        return ExpertStateKey(int(layer), (int(expert) - self.slot) // self.slots)

    def _expert_checkpoint_state(self, layer: int, expert: int) -> dict[str, Any]:
        import torch

        j = (int(expert) - self.slot) // self.slots
        rt = self.runtimes[layer]
        st = self._state(layer, expert)
        wk = f"moe{layer}.expert{expert}"
        anchors = (getattr(self.bridge.coordinator, "sparse_owner_factor_anchors", None) or {}).get((layer, j)) or {}
        return {
            "layer": int(layer), "expert": int(expert), "version": int(st.base_version),
            "scale_version": int(st.scale_version), "checksum": str(st.checksum),
            "codes_up": rt.state.t_up[j].detach().cpu(), "codes_dn": rt.state.t_dn[j].detach().cpu(),
            "alpha_up": float(rt.state.a_up[j]), "alpha_dn": float(rt.state.a_dn[j]),
            "master_up": rt.state.masters_up[j].detach().cpu(), "master_dn": rt.state.masters_dn[j].detach().cpu(),
            # In the kit's order: it forgets the oldest contributor first.
            "anchors": [(int(c), row.detach().cpu()) for c, row in anchors.items()],
            "recent_folded": [list(ids) for ids in self._recent_folded.get(wk, [])],
            **({"cohort_start_epochs": {int(v): int(e) for v, e in self.cohort_book.starts_of(wk).items()}}
               if getattr(self, "cohort_book", None) is not None else {}),
            "bridge": self._kit_bridge_state(layer, expert),
            "runtime": {
                name: getattr(rt, name)[j].item() for name in _RUNTIME_PER_EXPERT
                if isinstance(getattr(rt, name, None), torch.Tensor)
            },
            "step": int(self.step),
        }

    def _kit_bridge_state(self, layer: int, expert: int) -> dict[str, Any]:
        import copy

        lk = self._local_key_of(layer, expert)
        out: dict[str, Any] = {}
        for name in _BRIDGE_PER_EXPERT:
            table = getattr(self.bridge, name, None)
            if isinstance(table, dict) and lk in table:
                out[name] = copy.deepcopy(table[lk])
        return out

    def _restore_kit_bridge_state(self, layer: int, j: int, state: Mapping[str, Any]) -> None:
        from mesh.runtime.async_expert_state import ExpertStateKey

        lk = ExpertStateKey(int(layer), int(j))
        for name, value in (state or {}).items():
            table = getattr(self.bridge, name, None)
            if name in _BRIDGE_PER_EXPERT and isinstance(table, dict):
                table[lk] = value

    def checkpoint_on_taking_the_slot(self) -> dict[str, Any] | None:
        """A holder's first act after it rebuilt the slot: a checkpoint of its own term.

        It covers whatever was replayed, and it no longer depends on any file
        or manifest of an earlier holder (which may still be running and
        writing).  Without one, a later holder could find only the earlier
        holder's manifest, altered after it lost the slot.
        """
        if not (self.restored or self._dirty):
            return None
        if self._dirty and not self._settled():
            raise RuntimeError("the slot is not settled after the journal replay")
        changed = {f"moe{layer}.expert{e}": self._expert_checkpoint_state(layer, e) for layer, e in sorted(self._dirty)}
        # Everything on disk was replayed and is live: the checkpoint reflects all of it.
        self._own_entry_base = int(self.journal._own_entries)
        self._own_entry_log = []
        coverage = self.journal.coverage_now()
        info = self.ckpt.write(
            host_seed=self.seed, changed=changed, coverage=coverage,
            total_folds=int(getattr(self.bridge.coordinator, "total_folds", 0)),
        )
        info.update(folds_covered=self._folds_since_ckpt, ts=round(time.time(), 3), on_taking_the_slot=True)
        self.journal.start_new_file()
        if str(getattr(self.args, "journal_history", "drop")) != "keep":
            info["journal_files_deleted"] = self.journal.drop_covered(
                coverage, keep_bytes=self._journal_keep_bytes(), allow=self._journal_delete_rule())
        if self.replicator is not None:
            self.replicator.checkpoint_changed()
        self._dirty.clear()
        self._folds_since_ckpt = 0
        self._last_ckpt_mono = time.monotonic()
        self.checkpoint_log.append(info)
        return info

    def maybe_checkpoint(self, *, force: bool = False) -> dict[str, Any] | None:
        every_n = int(getattr(self.args, "checkpoint_every_folds", 0) or 0)
        every_s = float(getattr(self.args, "checkpoint_every_s", 0.0) or 0.0)
        if (every_n <= 0 and every_s <= 0 and not force) or not self._dirty or self._replaying:
            return None
        due = force or (every_n > 0 and self._folds_since_ckpt >= every_n) or (
            every_s > 0 and time.monotonic() - self._last_ckpt_mono >= every_s
        )
        if not due:
            return None
        settled = self._settled_experts()
        if not settled:
            return None
        changed = {f"moe{layer}.expert{e}": self._expert_checkpoint_state(layer, e) for layer, e in settled}
        versions = {wk: int(row["version"]) for wk, row in self.ckpt.experts.items()}
        versions.update({wk: int(st["version"]) for wk, st in changed.items()})
        coverage = self._coverage_with(versions)
        info = self.ckpt.write(
            host_seed=self.seed, changed=changed, coverage=coverage,
            total_folds=int(getattr(self.bridge.coordinator, "total_folds", 0)),
        )
        del changed
        info["experts_not_settled_yet"] = len(self._dirty) - len(settled)
        info["folds_covered"] = self._folds_since_ckpt
        info["ts"] = round(time.time(), 3)
        # The journal continues in a new file; files the checkpoint covers are no longer needed for a takeover.
        self.journal.start_new_file()
        if str(getattr(self.args, "journal_history", "drop")) != "keep":
            info["journal_files_deleted"] = self.journal.drop_covered(
                coverage, keep_bytes=self._journal_keep_bytes(), allow=self._journal_delete_rule())
        if self.replicator is not None:
            self.replicator.checkpoint_changed()
        self._dirty.difference_update(settled)
        self._folds_since_ckpt = 0 if not self._dirty else min(self._folds_since_ckpt, len(self._dirty))
        self._last_ckpt_mono = time.monotonic()
        self.checkpoint_log.append(info)
        return info

    # -- wire id <-> local id -----------------------------------------------
    def _local_key(self, key):
        from mesh.runtime.async_expert_state import ExpertStateKey

        e = int(key.expert_id)
        if e % self.slots != self.slot:
            raise KeyError(f"{key.wire_key} is not in slot {self.slot}")
        return ExpertStateKey(int(key.layer_index), (e - self.slot) // self.slots)

    def _wire_key(self, key):
        from mesh.runtime.async_expert_state import ExpertStateKey

        return ExpertStateKey(int(key.layer_index), self.slot + int(key.expert_id) * self.slots)

    def _wire_key_str(self, local_wire_key: str) -> str:
        layer_s, expert_s = str(local_wire_key).split(".expert")
        return f"{layer_s}.expert{self.slot + int(expert_s) * self.slots}"

    def _wire_state(self, artifact):
        """A state artifact the kit produced, under its wire expert id (same payload)."""
        import dataclasses as _dc

        from mesh.runtime.async_expert_state import ExpertStateArtifact

        return ExpertStateArtifact(
            manifest=_dc.replace(artifact.manifest, key=self._wire_key(artifact.manifest.key)),
            payload=artifact.payload,
        )

    def _offer(self, worker_id: int, artifact, *, check_cohort: bool = True, **kw):
        """One evidence row from the wire into the kit's inbox."""
        import dataclasses as _dc

        from mesh.model.federated_relora_controller import EvidenceDisposition
        from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence

        man = artifact.manifest
        try:
            local_key = self._local_key(man.key)
        except KeyError:
            self._count_dropped_row("not_this_slots_expert", man)
            return EvidenceDisposition.DROPPED
        pol = self.policy
        book = getattr(self, "cohort_book", None)
        if book is not None:
            # Sealed census: the row's cohort at the census this slot holds now (or the one before),
            # after the re-draws its version has had.  The epoch is kept for the journal: the fold
            # check recomputes the membership from the signed record of that epoch.
            if check_cohort and bool(pol.owner_verify_cohort):
                census = self.census_view.current()
                took, widen = book.admits(
                    census, wire_key=str(man.key.wire_key), layer_ordinal=int(man.key.layer_index),
                    expert_id=int(man.key.expert_id), base_version=int(man.base_version), composer_id=int(man.composer_id))
                if not took:
                    self.non_cohort_refused += 1
                    self._count_dropped_row(
                        "outside_the_cohort", man,
                        detail=f"sample_k={int(pol.sample_k)} census_epoch={census.epoch} learners={census.learners} redraws={widen}")
                    return EvidenceDisposition.DROPPED
                self._row_census[str(man.idempotency_key)] = int(census.epoch)
                self.census_rows_admitted_by_widen[widen] = self.census_rows_admitted_by_widen.get(widen, 0) + 1
                if len(self._row_census) > 200_000:
                    self._row_census.clear()
        elif check_cohort and int(pol.sample_k) > 0 and bool(pol.owner_verify_cohort):
            from mesh.runtime.expert_sync_scale import hash_sample_cohort_member, resolve_sampling_fleet_size

            fleet = resolve_sampling_fleet_size(pol, fallback_world_size=max(1, self.slots))
            if int(pol.sample_k) < fleet - 1 and not hash_sample_cohort_member(
                layer_ordinal=int(man.key.layer_index), expert_id=int(man.key.expert_id),
                base_version=int(man.base_version), composer_id=int(man.composer_id),
                owner_id=self.slot, sample_k=int(pol.sample_k), fleet_size=fleet,
            ):
                self.non_cohort_refused += 1
                self._count_dropped_row("outside_the_cohort", man, detail=f"sample_k={int(pol.sample_k)} fleet_size={fleet}")
                return EvidenceDisposition.DROPPED
        g_ik = str(man.idempotency_key)
        # A row one of the expert's last folds already consumed (the relay delivers it again
        # when its acknowledgement was lost with the previous holder): never a second fold.
        if not self._replaying and any(g_ik in ids for ids in self._recent_folded.get(man.key.wire_key, ())):
            self.duplicates_of_folded_rows += 1
            return EvidenceDisposition.DUPLICATE
        if self.window is not None and not self._replaying:
            # The row waits for its expert's window (still unacknowledged at the relay).
            in_flight = self._window_in_flight.get(man.key.wire_key)
            if in_flight is not None and g_ik in in_flight[1]:
                return EvidenceDisposition.DUPLICATE
            placed = self.window.put(
                man.key.wire_key, sender=int(man.composer_id), base_version=int(man.base_version),
                sequence=int(man.snapshot_sequence), ident=g_ik, item=(worker_id, artifact, dict(kw)),
            )
            if placed == "queued":
                return EvidenceDisposition.ADMITTED
            if placed != "duplicate": _said_hooks.owner_row_dropped(self, f"window_{placed}", man)
            return EvidenceDisposition.DUPLICATE if placed == "duplicate" else EvidenceDisposition.DROPPED
        return self._admit_to_kit(worker_id, artifact, **kw)

    def _count_dropped_row(self, reason: str, man, *, detail: str = "") -> None:
        """A row this slot drops before the kit sees it: counted by reason (the status file's
        ``rows_dropped_by_reason``) and said in the log, the first of a reason and every 256th."""
        table = self.__dict__.setdefault("rows_dropped_by_reason", {})
        n = table[reason] = int(table.get(reason, 0)) + 1
        if n == 1 or n % 256 == 0:
            try:
                key = str(man.key.wire_key)
            except Exception:  # noqa: BLE001
                key = "?"
            print(f"[slot {self.slot}] OWNER_EVIDENCE_ROW_DROPPED reason={reason} count={n} expert={key} "
                  f"composer_id={int(getattr(man, 'composer_id', -1))} base_version={int(getattr(man, 'base_version', -1))} {detail}",
                  flush=True)

    def _admit_to_kit(self, worker_id: int, artifact, **kw):
        """One verified row into the kit's inbox, under its local expert id."""
        import dataclasses as _dc

        from mesh.model.federated_relora_controller import EvidenceDisposition
        from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence

        man = artifact.manifest
        local_key = self._local_key(man.key)
        local = FederatedHeadEvidence(manifest=_dc.replace(man, key=local_key), payload=artifact.payload)
        g_ik, l_ik = str(man.idempotency_key), str(local.manifest.idempotency_key)
        if not self._replaying and any(g_ik in ids for ids in self._recent_folded.get(man.key.wire_key, ())):
            self.duplicates_of_folded_rows += 1
            return EvidenceDisposition.DUPLICATE
        self._l2g_ik[l_ik] = g_ik
        self._g2l_ik[g_ik] = l_ik
        # Keep the learner's bytes for the journal.  A row delivered a second
        # time while its first copy still waits in the inbox must not drop them.
        first_copy = l_ik not in self._raw_by_local_ik
        if first_copy:
            self._raw_by_local_ik[l_ik] = artifact.to_bytes()
        disp = self.controller.receive_evidence(worker_id, local, **kw)
        if disp == EvidenceDisposition.ADMITTED and not self._replaying:
            self.evidence_admitted += 1
        elif disp != EvidenceDisposition.ADMITTED and first_copy:
            self._raw_by_local_ik.pop(l_ik, None)
        return disp

    def _keep_idle_experts_healthy(self) -> None:
        """An expert a slot worker holds no pending work for is IDLE, not stuck.

        The kit ages every key in steps since its last fold and, past about a hundred, walks its
        recovery ladder for a stuck key: a repair keyframe, then quarantine fences, each a new
        version that is a full copy whose quarantine refuses evidence naming an older base
        version.  A slot worker's step clock is its own (one step per fold of any of the slot's
        experts, one every few seconds otherwise), so an expert with no rows yet (during a
        learner's cold join, in a small fleet, or while waiting for a fold window) reached that
        age in about ten minutes and entered a quarantine-fence loop that rejected learners'
        evidence.  Here the age of every expert that is healthy and has no pending rows or
        in-flight recovery/fold work in the kit is restarted; an expert whose rows do not fold
        or that has an open fold tail, restart pin, repair fence or uninstalled base keeps
        ageing, and the ladder still applies to it and to any key already marked non-healthy."""
        if getattr(self, "_idle_health_step", None) == int(self.step):
            return          # ages are counted in steps: nothing to restart until the step moves
        self._idle_health_step = int(self.step)
        from mesh.model.federated_relora_resilience import KeyRecovery
        from mesh.runtime.async_expert_state import ExpertStateKey

        records = self.controller._key_recovery()
        in_flight = {local_key for local_key, _idents in self._window_in_flight.values()}
        check_kit = not bool(getattr(self, "_replaying", False))
        if check_kit and not self.controller.fold_policy_ready(int(self.step)):
            return
        inbox = self.controller.evidence_inbox if check_kit else None
        pending_folds = (getattr(self.controller, "_pending_owner_folds", None) or ()) if check_kit else ()
        restart_pins = (getattr(self.bridge, "_restart_epoch_pins", None) or ()) if check_kit else ()
        resume_blocked = (getattr(self.controller, "_resume_keyframe_blocked", None) or ()) if check_kit else ()
        open_txns = set(self.controller._open_fold_transactions() or ()) if check_kit else ()
        fleet_clock_fn = None
        if check_kit:
            from mesh.runtime.fold_cadence import fleet_clock as _fleet_clock
            fleet_clock_fn = _fleet_clock
        wall = time.time()
        for layer in range(self.shape["layers"]):
            rt = self.runtimes[layer] if check_kit else None
            if check_kit and rt.config.fold_every_tokens and not fleet_clock_fn(rt).observed:
                continue
            q_flags = getattr(rt, "quarantined_experts", None) if check_kit else None
            for j in range(self.n_local):
                key = ExpertStateKey(layer, j)
                if key in in_flight:
                    continue
                if check_kit and (
                    inbox.pending_for_key(key)
                    or key in pending_folds
                    or key in restart_pins
                    or key in resume_blocked
                    or key in open_txns
                    or self.bridge.fold_in_progress(key)
                    or (q_flags is not None and bool(q_flags[j]))
                    or self.bridge.issued_floor(key) > int(rt.base_versions[j])
                ):
                    continue
                record = records.get(key)
                if record is None:
                    records[key] = KeyRecovery(last_step=int(self.step), last_at=wall)
                elif record.state == "HEALTHY":
                    record.last_step = max(int(record.last_step), int(self.step))
                    record.last_at = wall

    def _release_due_windows(self) -> int:
        """Hand the kit the rows of every expert whose window has closed.  An expert whose
        previous batch the kit has not folded yet waits; so do experts beyond the few the slot
        can fold next (their queues go on collecting rows meanwhile)."""
        q = self.window
        if q is None or self._replaying:
            return 0
        self._keep_idle_experts_healthy()
        inbox = self.controller.evidence_inbox
        for wk, (local_key, _idents) in list(self._window_in_flight.items()):
            if not inbox.pending_for_key(local_key):
                del self._window_in_flight[wk]
        released = 0
        for wk in q.due():
            if len(self._window_in_flight) >= self._window_max_in_flight:
                break
            if wk in self._window_in_flight:
                continue
            items = q.take(wk)
            if not items:
                continue
            idents = set()
            local_key = None
            for worker_id, artifact, kw in items:
                local_key = self._local_key(artifact.manifest.key)
                disp = self._admit_to_kit(worker_id, artifact, **kw)
                if str(getattr(disp, "value", disp)).lower() in ("admitted", "accepted"):
                    idents.add(str(artifact.manifest.idempotency_key))
                else:
                    self.window_rows_not_admitted_by_the_kit += 1
            if idents and local_key is not None:
                self._window_in_flight[wk] = (local_key, frozenset(idents))
            released += 1
        return released

    def _prune_id_maps(self, still_pending_wire_ids) -> None:
        keep = set(still_pending_wire_ids)
        if len(self._g2l_ik) <= 4 * max(64, len(keep)):
            return
        for g in [g for g in self._g2l_ik if g not in keep]:
            l_ik = self._g2l_ik.pop(g, None)
            if l_ik is not None:
                self._l2g_ik.pop(l_ik, None)
                self._raw_by_local_ik.pop(l_ik, None)

    # -- wrappers around the kit's fold and publish ------------------------
    def _send_evidence(self, *a, **k):
        return None

    def _send_state(self, artifact, *a, **k):
        wire = self._wire_state(artifact)
        if "folded_evidence_keys" in k and k["folded_evidence_keys"] is not None:
            k = dict(k, folded_evidence_keys=[self._l2g_ik.get(str(x), str(x)) for x in k["folded_evidence_keys"]])
        if self._replaying or self.mesh is None:
            self._replay_artifacts[wire.manifest.key.wire_key] = wire
            return {"status": "stored", "replay": True}
        t0 = time.monotonic()
        raw_len = len(wire.to_bytes())
        out = self.mesh.send_state(wire, *a, **k)
        self.publishes.append({
            "ts": round(time.time(), 3), "wire_key": wire.manifest.key.wire_key,
            "new_version": int(wire.manifest.new_version), "kind": str(wire.manifest.kind),
            "bytes": raw_len, "ms": round((time.monotonic() - t0) * 1000.0, 2),
        })
        return out

    def _journaled_commit(self, *c_args, **c_kwargs):
        key = c_kwargs.get("key") if "key" in c_kwargs else c_args[0]
        roster = c_kwargs.get("evidence", c_kwargs.get("artifacts", c_args[1] if len(c_args) > 1 else ()))
        rows = [a for a in roster if a is not None]
        t0 = time.monotonic()
        res = self._orig_commit(*c_args, **c_kwargs)
        fold_ms = (time.monotonic() - t0) * 1000.0
        if res is None:
            return res
        art = res.artifact
        wire_key = self._wire_key(key)
        local_ids = [str(a.manifest.idempotency_key) for a in rows]
        journal_bytes = 0
        j_ms = 0.0
        if not self._replaying:
            tj = time.monotonic()
            # The journal keeps the rows exactly as the learners sent them.
            raw_rows = []
            for a, l_ik in zip(rows, local_ids):
                raw = self._raw_by_local_ik.get(l_ik)
                if raw is None:
                    raise RuntimeError(f"no wire bytes kept for a folded row of {wire_key.wire_key}")
                raw_rows.append(raw)
            journal_bytes = self.journal.append({
                "v": 1, "slot": self.slot, "term": self.term, "wire_key": wire_key.wire_key,
                "layer": int(wire_key.layer_index), "expert": int(wire_key.expert_id),
                "new_version": int(art.manifest.new_version),
                "new_checksum": str(art.manifest.new_checksum),
                "rows": raw_rows,
                "ts_ms": int(time.time() * 1000),
                **self._census_journal_fields(wire_key.wire_key, int(art.manifest.new_version),
                                              [self._l2g_ik.get(l_ik, l_ik) for l_ik in local_ids]),
            })
            j_ms = (time.monotonic() - tj) * 1000.0
            self._own_entry_log.append((wire_key.wire_key, int(art.manifest.new_version)))
        elif getattr(self, "cohort_book", None) is not None:
            self._census_note_replayed(wire_key.wire_key, int(art.manifest.new_version))
        wk_s = wire_key.wire_key
        recent = self._recent_folded.setdefault(wk_s, [])
        recent.append([self._l2g_ik.get(l_ik, l_ik) for l_ik in local_ids])
        del recent[:-RECENT_FOLDS_KEPT]
        self._last_journalled[wk_s] = int(art.manifest.new_version)
        prev_cs = self._last_checksum.get(wk_s) or str(getattr(art.manifest, "base_checksum", "") or "")
        new_cs = str(art.manifest.new_checksum or "")
        if not self._replaying and prev_cs and new_cs and prev_cs == new_cs:
            self.unchanged_digest_versions += 1
        if new_cs:
            self._last_checksum[wk_s] = new_cs
        self._dirty.add((int(wire_key.layer_index), int(wire_key.expert_id)))
        self._folds_since_ckpt += 1
        for l_ik in local_ids:
            self._journalled_ik.add(l_ik)
            self._raw_by_local_ik.pop(l_ik, None)
        if len(self._journalled_ik) > 200_000:
            self._journalled_ik.clear()
        self.folds.append({
            "ts": round(time.time(), 3), "wire_key": wire_key.wire_key,
            "new_version": int(art.manifest.new_version), "fold_ms": round(fold_ms, 2),
            "journal_ms": round(j_ms, 2), "journal_bytes": journal_bytes,
            "contributors": sorted(int(a.manifest.composer_id) for a in rows),
            "evidence_ids": [self._l2g_ik.get(l_ik, l_ik) for l_ik in local_ids],
            "evidence_bytes": sum(len(a.payload) for a in rows),
            "replayed": bool(self._replaying),
        })
        return res

    def _census_journal_fields(self, wire_key: str, new_version: int, row_ids) -> dict:
        """What a journal entry keeps under a sealed census ({} without one): the census epoch
        this slot holds as it makes the version (the version's cohort counts its re-draws from
        there), and for each folded row the epoch it was admitted at, with the validators' signed
        record of every such epoch.  The fold check recomputes each row's membership from these."""
        book = getattr(self, "cohort_book", None)
        if book is None:
            return {}
        census = self.census_view.current()
        book.note_version(wire_key, int(new_version), int(census.epoch))
        row_epochs = [int(self._row_census.pop(str(i), 0)) for i in row_ids]
        records = []
        for epoch in sorted({e for e in row_epochs if e > 0}):
            raw = self.census_view.raw_of(epoch)
            if raw:
                records.append([int(epoch), bytes(raw)])
        return {"census": {"epoch": max(1, int(census.epoch)), "rows": row_epochs, "records": records}}

    def _census_note_replayed(self, wire_key: str, new_version: int) -> None:
        """A replayed entry's version began at the census epoch its entry recorded."""
        entry = getattr(self, "_replay_entry", None) or {}
        epoch = int(((entry.get("census") or {}).get("epoch")) or 1)
        self.cohort_book.note_version(wire_key, int(new_version), epoch)

    def _journaled_keyframe(self, wire_key, *k_args, **k_kwargs):
        """The kit can give an expert a new version WITHOUT a fold: a repair
        keyframe carries the same parameters under the next version number.
        A holder that replays the journal must make the same step, so it is
        journalled like a fold with no evidence."""
        art = self._orig_encode_keyframe(wire_key, *k_args, **k_kwargs)
        if art is not None:
            key0 = self._wire_key(art.manifest.key)
            self._last_journalled[key0.wire_key] = int(art.manifest.new_version)
            self._dirty.add((int(key0.layer_index), int(key0.expert_id)))
            if self._replaying and getattr(self, "cohort_book", None) is not None:
                self._census_note_replayed(key0.wire_key, int(art.manifest.new_version))
        if art is not None and not self._replaying:
            key = self._wire_key(art.manifest.key)
            prev_cs = self._last_checksum.get(key.wire_key) or str(getattr(art.manifest, "base_checksum", "") or "")
            new_cs = str(art.manifest.new_checksum or "")
            if not prev_cs or (new_cs and prev_cs == new_cs):
                self.unchanged_digest_versions += 1
            if new_cs:
                self._last_checksum[key.wire_key] = new_cs
            nbytes = self.journal.append({
                "v": 1, "slot": self.slot, "term": self.term, "wire_key": key.wire_key,
                "layer": int(key.layer_index), "expert": int(key.expert_id),
                "new_version": int(art.manifest.new_version),
                "new_checksum": str(art.manifest.new_checksum),
                "rows": [], "rekey": True, "ts_ms": int(time.time() * 1000),
                **self._census_journal_fields(key.wire_key, int(art.manifest.new_version), []),
            })
            self._own_entry_log.append((key.wire_key, int(art.manifest.new_version)))
            self.rekeys.append({
                "ts": round(time.time(), 3), "wire_key": key.wire_key,
                "new_version": int(art.manifest.new_version), "journal_bytes": nbytes,
            })
        return art

    # -- state queries ----------------------------------------------------
    def _state(self, layer: int, expert: int, *, checksum: bool = True):
        """Authoritative state of a wire expert id of this slot."""
        return self.bridge.read_authoritative_state(
            runtime_index=layer, expert_id=(int(expert) - self.slot) // self.slots, force_checksum=checksum,
        )

    def _drive(self, *, mutate: bool = True) -> None:
        if not self._replaying:
            self._keep_idle_experts_healthy()
        self._release_due_windows()
        self.controller._fold_ready_owner_evidence(completed_step=self.step)
        self.controller._flush_state_batches(completed_step=self.step)
        self.controller.poll(completed_step=self.step, mutate=mutate)

    # -- replay ------------------------------------------------------------
    def replay_journal(self) -> None:
        from mesh.runtime.async_expert_state import ExpertStateKey
        from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence

        entries = self._tail if self._tail is not None else self.journal.read_all()
        self._replay_artifacts: dict[str, Any] = {}
        if not entries:
            return
        self.phase = "replaying"
        self._replaying = True
        t0 = time.monotonic()
        # A replay makes the version steps the journal records and no other.  The kit counts an expert's
        # age in this worker's steps and gives an expert that is long without a fold a version step of
        # its own; the journal already records every such step the holder's kit made.  So during a replay
        # the ages of healthy experts are restarted with every step (as under a fold window), and at the end
        # every expert must stand at the last version the journal (or the checkpoint) records for it.
        # The step itself advances as before: when a replayed fold is done, and every 0.3 s while one is
        # waited for (a fold of fewer rows than the quorum is made at a deadline counted in steps: a replay
        # that stepped every 5 s stood two minutes on one such record).
        stall_step_s = float(getattr(self.args, "replay_stall_step_s", 0.3) or 0.3)
        expected: dict[tuple[int, int], int] = {}
        try:
            for n, entry in enumerate(entries):
                key = ExpertStateKey(int(entry["layer"]), int(entry["expert"]))
                want = int(entry["new_version"])
                self._replay_entry = entry
                expected[(int(key.layer_index), int(key.expert_id))] = want
                self._keep_idle_experts_healthy()
                if entry.get("rekey"):
                    # A version step without a fold: make the same step.
                    self._orig_encode_keyframe(self._local_key(key).wire_key, reason="journal-replay")
                    self.step += 1
                    self._drive()
                    st = self._state(key.layer_index, key.expert_id)
                    if int(st.base_version) != want or str(st.checksum) != str(entry["new_checksum"]):
                        raise RuntimeError(
                            f"journal replay diverged at entry {n} ({entry['wire_key']} keyframe): "
                            f"version {int(st.base_version)} checksum {st.checksum} "
                            f"!= recorded v{want} {entry['new_checksum']}"
                        )
                    self.replayed_folds += 1
                    continue
                for raw in entry["rows"]:
                    art = FederatedHeadEvidence.from_bytes(bytes(raw))
                    self._offer(int(art.manifest.composer_id), art, check_cohort=False)
                deadline = time.monotonic() + float(self.args.replay_fold_timeout_s)
                bumped = time.monotonic()
                self.step += 1
                folds_seen = len(self.folds)
                while int(self._state(key.layer_index, key.expert_id, checksum=False).base_version) < want:
                    if time.monotonic() > deadline:
                        raise RuntimeError(
                            f"journal replay stalled at entry {n} ({entry['wire_key']} -> v{want})"
                        )
                    # A folded version activates one step later: advance the
                    # step as soon as the fold is done (and slowly otherwise).
                    if len(self.folds) > folds_seen or time.monotonic() - bumped >= stall_step_s:
                        folds_seen = len(self.folds)
                        self.step += 1
                        bumped = time.monotonic()
                        self._keep_idle_experts_healthy()
                    self._drive()
                    time.sleep(0.001)
                st = self._state(key.layer_index, key.expert_id)
                if int(st.base_version) != want or str(st.checksum) != str(entry["new_checksum"]):
                    raise RuntimeError(
                        f"journal replay diverged at entry {n} ({entry['wire_key']}): "
                        f"version {int(st.base_version)} checksum {st.checksum} "
                        f"!= recorded v{want} {entry['new_checksum']}"
                    )
                self.replayed_folds += 1
                self._write_status()
            self._verify_replayed_versions(expected)
        finally:
            self._replaying = False
        self.replay_s = time.monotonic() - t0

    def _verify_replayed_versions(self, expected: Mapping[tuple[int, int], int]) -> None:
        """After a replay: every expert of the slot stands at the last version the journal records for it,
        or, with no record in the replayed tail, at its checkpointed (or first) version."""
        base = {wk: int(row["version"]) for wk, row in (self.ckpt.experts or {}).items()} if self.restored else {}
        wrong = []
        for layer in range(self.shape["layers"]):
            for e in self.owned:
                want = expected.get((layer, int(e)), base.get(f"moe{layer}.expert{e}", 0))
                got = self._live_version(layer, e)
                if int(got) != int(want):
                    wrong.append(f"moe{layer}.expert{e} v{got} (journal: v{want})")
        if wrong:
            raise RuntimeError(
                f"journal replay made version steps the journal does not record: {', '.join(wrong[:8])}"
                + (f" and {len(wrong) - 8} more" if len(wrong) > 8 else ""))

    # -- relay ------------------------------------------------------------
    def _still_holder(self, *, force: bool = False) -> bool:
        holder, term = self.map_view.current(force=force).holder(self.slot)
        return bytes(holder) == self.pubkey and int(term) == self.term

    def _writer_auth(self, payload: bytes, _channel: str = "evl-state") -> bytes:
        if not self._still_holder(force=True):
            self.fenced = "slot moved or term changed"
            self.stop.set()
            raise RuntimeError("this host no longer holds the slot")
        self._replica_wait()
        # What this version IS, signed for the learners (a relay serves them frames it built
        # itself; they check any of them against this): one artifact per publication.
        head = None
        try:
            from mesh.runtime.async_expert_state import ExpertStateArtifact

            head = self._OH.sign_version_head(
                host_seed=self.seed, run_id=self.run_id, slot=self.slot, term=self.term,
                manifest=ExpertStateArtifact.from_bytes(bytes(payload)).manifest,
            )
        except Exception:  # noqa: BLE001 - a container of several artifacts carries no head:
            head = None    # learners refuse those versions (counted on their side)
        return self._OH.sign_writer_auth(
            host_seed=self.seed, run_id=self.run_id, slot=self.slot, term=self.term, payload=payload,
            version_head=head,
        )

    def _member_key_lookup(self, run_id: str, composer_id: int):
        """Key of the live admitted member of the existing tier whose composer range holds
        ``composer_id`` (None when there is none): the one member directory the relays use
        too, read from the control store, where a revoked or a fenced member holds nothing
        (at most 2 s after the record)."""
        from mesh.control.member_directory import directory_for

        if str(run_id) != str(self.run_id):
            return None
        directory = directory_for(self, "_member_directory", self.store, getattr(self, "ro", None))
        return directory.lookup(int(composer_id)) if directory is not None else None

    def _register_metadata(self):
        from mesh.runtime.backbone import mailbox_auth as MA

        auth = MA.sign_mailbox_poll_auth(
            run_id=self.run_id, composer_id=self.slot, cursor=MA.REGISTER_CURSOR, ack_through=0, seed=self.seed,
        )
        return ((MA.POLL_AUTH_METADATA_KEY, auth),)

    def _wait_for_the_first_census(self) -> None:
        """Under a sealed census a slot takes no row before it holds a census record: a row
        admitted without one could not be checked against a signed count afterwards.  The
        validators issue the first record as they start; the wait is bounded (three census
        periods), after which the slot serves and says so in its log and status."""
        view = getattr(self, "census_view", None)
        if view is None:
            return
        deadline = time.monotonic() + 3.0 * float(self.census_rule.epoch_s) + 10.0
        while view.current(force=True).epoch <= 0 and time.monotonic() < deadline and not self.stop.is_set():
            time.sleep(0.5)
        self.census_missing_at_start = view.current().epoch <= 0
        if self.census_missing_at_start:
            print(f"[owner-slot {self.slot}] OWNER_CENSUS_MISSING no census record after "
                  f"{3.0 * float(self.census_rule.epoch_s) + 10.0:.0f} s: every row is admitted until one is issued", flush=True)

    def attach_relay(self) -> None:
        from mesh.control import learner_tier as LT

        self._wait_for_the_first_census()
        from mesh.control import schema as S
        from mesh.runtime.backbone.client import BackboneConnection, BackboneExpertMesh
        from mesh.wire import ids

        rp = S.Partition(self.run_id, "relays")

        def _active_relays() -> dict[bytes, bytes]:
            out: dict[bytes, bytes] = {}
            rows, _ = self.store.range_prefix(rp.key("relay/"), page=256)
            for row in rows:
                try:
                    rec = S.RELAY_RECORD.decode(row.value)
                    if rec.get("status") == "active":
                        peer = bytes(rec["peer_id"])
                        out[peer] = ids.pubkey_from_peer_id(peer)
                except Exception:  # noqa: BLE001
                    continue
            return out

        verifier = LT.LearnerAuthVerifier(
            self.store, self.ro, active_relays=_active_relays,
            admission_store=LT.LearnerAdmissionStore(self.store, self.ro),
        )
        verifier.start_cache()
        self.verifier = verifier
        # A slot's mailbox lives on ONE relay chosen by the slot number from the
        # sealed relay list, whichever host holds the slot: evidence a dead
        # holder had not acknowledged is then exactly where the next holder
        # reads.  (Polling "this host's relay" left it on the dead host's.)
        sealed_relays = [str(r) for r in ((self.ro.get("legacy_trunk_home") or {}).get("relays") or [])]
        if sealed_relays:
            self.relay_endpoint = sealed_relays[self.slot % len(sealed_relays)]
            region = ""   # the relay fills in its own region
            from mesh.runtime import trunk_seats as _trunk_seats
            if _trunk_seats.enabled(self.ro):
                # sealed relay_ids: the entry is a seat NAME; dial the address of the key that holds it
                # now (looked up when the slot starts: a running slot does not follow a later move)
                _seat_dir = _trunk_seats.directory_from_env(
                    self.ro, {"MESH_OPEN_ADMISSION_ETCD_ENDPOINTS": str(getattr(self.args, "etcd", "") or "")})
                if _seat_dir is not None:
                    self.relay_endpoint = _seat_dir.resolve(self.relay_endpoint)
        else:
            self.relay_endpoint = str(self.args.relay)
            region = str(self.args.relay_region)
        self.conn = BackboneConnection(
            endpoint=self.relay_endpoint, run_id=self.run_id, composer_id=self.slot, node_id=self.slot,
            weight=1.0, region=region, world_size=self.slots, membership_epoch=0,
            register_metadata_fn=self._register_metadata,
        )
        slots = self.slots
        slot = self.slot

        def _owned(key) -> bool:
            wk = str(getattr(key, "wire_key", key))
            s = self._OH.slot_of_wire_key(wk, slots)
            return s == slot

        self.mesh = BackboneExpertMesh(
            self.conn, world_size=self.slots, poll_interval_s=0.05, poll_wait_ms=200,
            expert_lane_policy=self.policy, evidence_guard=make_owner_evidence_guard(verifier),
            require_signed_evidence=True, owned_keys=_owned,
        )
        self.evidence_guard = self.mesh._evidence_guard
        # the owner verifies the author of every evidence batch itself; for a member of the
        # existing tier it reads the member's key from the control store
        self.mesh.evidence_member_key_lookup = self._member_key_lookup
        self.mesh.writer_auth_fn = self._writer_auth
        self.mesh.mailbox_auth_seed = self.seed
        self.mesh.poll_auth_run_object = self.ro    # the client signs its Polls whenever the run is public

        def _owner_host_map_raw() -> bytes:
            # the validator-signed map as stored: a learner verifies it with its run object
            row, _rev = self.store.get(self._OH._partition(self.run_id).key(self._OH.KEY_MAP))
            return bytes(row.value) if row is not None else b""

        # sent with every fold policy response, so the receiver can check this host's signature
        self.mesh.owner_host_map_provider = _owner_host_map_raw
        self.mesh.evl_pull_disabled = True
        self._bridge_view = _BridgeView(self)
        self._controller_view = _ControllerView(self)
        self._mesh_view = _MeshView(self)

    def attach_controller(self) -> None:
        """Start reading the slot's mailbox.  The relay client is given the
        wire-id view of the controller, the controller the local-id view of
        the relay client."""
        self.mesh.attach_controller(self._controller_view)
        self.controller._expert_mesh = self._mesh_view

    def relay_versions(self) -> dict[str, tuple[int, str]]:
        from mesh.runtime.backbone import backbone_pb2 as pb

        out: dict[str, tuple[int, str]] = {}
        cursor = ""
        while True:
            md = [("x-mesh-evl-metadata-only", "1"), ("x-mesh-evl-cursor", cursor), ("x-mesh-evl-page-limit", "2048")]
            more = False
            last = cursor
            for resp in self.conn.stub.SyncExperts(
                pb.SyncExpertsRequest(run_id=self.run_id, composer_id=self.slot, want_all=True),
                metadata=md, timeout=60.0,
            ):
                for item in resp.items:
                    out[str(item.wire_key)] = (int(item.new_version), str(item.new_checksum))
                    last = max(last, str(item.wire_key))
                if resp.done:
                    more = bool(resp.truncated)
            if not more or last == cursor:
                break
            cursor = last
        return out

    def publish_missing(self) -> int:
        """Publish what the relays lack: first versions, and a last replayed
        version whose publication the previous holder did not complete."""
        import torch

        from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
        from mesh.runtime.federated_relora_state import encode_federated_expert_state

        have = self.relay_versions()
        sent = 0
        for layer in range(self.shape["layers"]):
            for e in self.owned:
                key = ExpertStateKey(layer, e)
                st = self._state(layer, e)
                cur_v = int(st.base_version)
                relay_v = have.get(key.wire_key, (-1, ""))[0]
                if relay_v >= cur_v:
                    if relay_v > cur_v:
                        if self.replica_policy is not None:
                            self._refuse_slot(
                                f"REFUSED_STALE_OWNER_STATE: relay has {key.wire_key} v{relay_v}, this host's "
                                f"directory rebuilds v{cur_v}: it is behind what was published")
                        raise RuntimeError(
                            f"relay has {key.wire_key} v{relay_v}, journal rebuilds v{cur_v}: "
                            "the journal on this host is behind what was published"
                        )
                    relay_sum = str(have.get(key.wire_key, (-1, ""))[1] or "")
                    if self.replica_policy is not None and relay_sum and relay_sum != str(st.checksum):
                        self._refuse_slot(
                            f"REFUSED_STALE_OWNER_STATE: relay has {key.wire_key} v{relay_v} with checksum "
                            f"{relay_sum}, this host's directory rebuilds {st.checksum}")
                    continue
                replayed = self._replay_artifacts.get(key.wire_key)
                if (
                    replayed is not None
                    and int(replayed.manifest.new_version) == cur_v
                    and int(replayed.manifest.base_version) == relay_v
                ):
                    art = replayed
                else:
                    enc = encode_federated_expert_state(
                        st.codes, st.codes, st.alphas, st.carry, kind="keyframe",
                        base_version=-1, new_version=cur_v, scale_version=int(st.scale_version),
                        contribution_sequences=torch.full((1,), -1, dtype=torch.int64),
                    )
                    art = ExpertStateArtifact.create(
                        run_id=self.run_id, membership_epoch=0, key=key, kind="keyframe",
                        codec="federated-relora-state-v2", base_version=-1, new_version=cur_v,
                        update_id=f"slot{self.slot}-term{self.term}-{key.wire_key}-v{cur_v}",
                        source_step=0, activation_step=0, base_checksum="",
                        new_checksum=enc.state_checksum, payload=enc.payload,
                    )
                t0 = time.monotonic()
                raw_len = len(art.to_bytes())
                self.mesh.send_state(art)
                self.publishes.append({
                    "ts": round(time.time(), 3), "wire_key": key.wire_key, "new_version": int(art.manifest.new_version),
                    "kind": str(art.manifest.kind), "bytes": raw_len, "ms": round((time.monotonic() - t0) * 1000.0, 2),
                })
                sent += 1
        return sent

    def restate_inherited_heads(self) -> dict[str, Any]:
        """After taking the slot: state again, at this term, every head the previous holder wrote
        (module function above).  Never fatal: a head left unstated is one learners ask a repair
        keyframe for."""
        from mesh.runtime.async_expert_state import ExpertStateKey
        from mesh.runtime.backbone.client import _FANOUT_ALL_SLOT

        own: dict[str, tuple[int, str]] = {}
        for layer in range(self.shape["layers"]):
            for e in self.owned:
                st = self._state(layer, e)
                own[ExpertStateKey(layer, e).wire_key] = (int(st.base_version), str(st.checksum))

        def frames(payload: bytes, auth: bytes, idem: str):
            return self.mesh._deliver_frames(
                dest=_FANOUT_ALL_SLOT, payload=payload, kind=self._OH.HEAD_RESTATE_KIND, idem=idem, signed_rpc_auth=auth)

        if not self._still_holder(force=True):
            return {"listed": 0, "restated": 0, "already": 0, "skipped": {"not_the_holder": 1}, "calls": 0, "refused": []}
        return restate_inherited_heads(
            stub=self.conn.stub, run_object=self.ro, run_id=self.run_id, slot=self.slot, term=self.term,
            slots=self.slots, seed=self.seed, own_heads=own, frames_fn=frames,
        )

    # -- status -----------------------------------------------------------
    def _census_status(self):
        view = getattr(self, "census_view", None)
        if view is None:
            return None
        from mesh.runtime import expert_census as _EC

        cur = view.current()
        return dict(_EC.census_summary(self.census_rule, cur),
                    records_refused=int(view.refused),
                    rows_admitted_by_redraws={str(k): int(v) for k, v in sorted(self.census_rows_admitted_by_widen.items())},
                    versions_without_a_start_epoch=int(self.cohort_book.unplaced_versions),
                    missing_at_start=bool(getattr(self, "census_missing_at_start", False)))

    def _write_status(self, *, final: bool = False) -> None:
        mem = proc_status_bytes()
        mesh = self.mesh
        conn_metrics = {}
        if self.conn is not None:
            raw = getattr(self.conn, "metrics", None)
            conn_metrics = dict(raw) if isinstance(raw, dict) else {}
        ctrl_metrics = dict(getattr(self.controller, "_metrics", {})) if hasattr(self, "controller") else {}
        versions = {}
        if final or self.phase in ("serving", "stopped"):
            for layer in range(self.shape["layers"]):
                for e in self.owned:
                    if final:
                        st = self._state(layer, e, checksum=True)
                        versions[f"moe{layer}.expert{e}"] = [int(st.base_version), str(st.checksum)]
                    else:
                        versions[f"moe{layer}.expert{e}"] = [self._live_version(layer, e), ""]
        doc = {
            "slot": self.slot, "term": self.term, "pid": os.getpid(), "host_pubkey": self.pubkey.hex() if hasattr(self, "pubkey") else "",
            "phase": self.phase, "fenced": self.fenced, "ts": time.time(), "started_ts": self.t_start,
            "restated_heads": getattr(self, "restated_heads", None),
            "relay_endpoint": getattr(self, "relay_endpoint", ""),
            "owned_keys": [f"moe{layer}.expert{e}" for layer in range(self.shape["layers"]) for e in self.owned] if hasattr(self, "shape") else [],
            "vm_hwm_bytes": mem["vm_hwm_bytes"], "vm_rss_bytes": mem["vm_rss_bytes"],
            "folds_total": len(self.folds), "replayed_folds": self.replayed_folds, "replay_s": round(self.replay_s, 3),
            "keyframe_version_steps": len(self.rekeys),
            "unchanged_digest_versions": int(getattr(self, "unchanged_digest_versions", 0)),
            "first_versions_from": getattr(self, "genesis_source", ""),
            "adapter_scale": {"alpha": getattr(self, "adapter_alpha", None), "scaling": getattr(self, "adapter_scaling", ""),
                              "from": getattr(self, "adapter_source", "")},
            "fold_threads": int(getattr(self, "fold_threads", 0)),
            **({"fold_lean": dict(getattr(self.bridge.coordinator, "_lean_fold_counters", {}) or {})}
               if getattr(self, "fold_lean", False) else {}),
            "restored_from_checkpoint": self.restored,
            "checkpoints_written": self.ckpt.writes if hasattr(self, "ckpt") else 0,
            "checkpoint_bytes_written": self.ckpt.bytes_written if hasattr(self, "ckpt") else 0,
            "checkpoint_log": self.checkpoint_log[-200:],
            "journal_files_deleted": self.journal.files_deleted if hasattr(self, "journal") else 0,
            "journal_bytes_deleted": self.journal.bytes_deleted if hasattr(self, "journal") else 0,
            "duplicates_of_folded_rows": self.duplicates_of_folded_rows,
            "fold_window": (
                dict(self.window.summary(), rows_not_admitted_by_the_kit=self.window_rows_not_admitted_by_the_kit,
                     **({"token_clock": self.window_clock.summary()}
                        if getattr(self, "window_clock", None) is not None else {}),
                     experts_handed_to_the_kit_and_not_yet_folded=len(self._window_in_flight))
                if self.window is not None else None
            ),
            "replica": (dict(self.replicator.status(), wait_log=self.replica_waits[-200:] if not final else self.replica_waits)
                        if self.replicator is not None else None),
            "journal_entries_written": self.journal.entries_written if hasattr(self, "journal") else 0,
            "journal_bytes_written": self.journal.bytes_written if hasattr(self, "journal") else 0,
            "pending_ack_rows": int(mesh.pending_evidence_ack_count()) if mesh is not None else 0,
            "cursor": int(getattr(mesh, "_cursor", 0)) if mesh is not None else 0,
            "acked_through": int(getattr(mesh, "_installed_through", 0)) if mesh is not None else 0,
            "evidence_reanchored": int(getattr(self.bridge, "evidence_reanchored", 0)) if hasattr(self, "bridge") else 0,
            "refusals": {
                **{k: float(v) for k, v in conn_metrics.items() if "refused" in k or "rejected" in k or "drop" in k},
                **{k: float(v) for k, v in ctrl_metrics.items()
                   if "refused" in k or "rejected" in k or "stale" in k or "subsample" in k or "deferred_ack" in k or "fenced" in k},
            },
            "quarantine_evidence_fenced": float(ctrl_metrics.get("quarantine_evidence_fenced", 0.0)),
            "evidence_received": float(conn_metrics.get("evidence_received", 0.0)),
            "evidence_admitted": int(getattr(self, "evidence_admitted", 0)),
            "non_cohort_refused": int(getattr(self, "non_cohort_refused", 0) or 0),
            "census": self._census_status(),
            "rows_dropped_by_reason": dict(getattr(self, "rows_dropped_by_reason", {}) or {}),
            "evidence_accepted_on_admission_after_waiting": int(
                getattr(type(getattr(self, "evidence_guard", None)), "accepted_on_admission", 0)
            ),
            "evidence_accepted_on_ended_lease": int(
                getattr(type(getattr(self, "evidence_guard", None)), "accepted_on_ended_lease", 0)
            ),
            "owner_refused_deliveries": list(getattr(getattr(self, "evidence_guard", None), "refused_deliveries", []) or [])[-5000:],
            "owner_guard_verified": int(getattr(getattr(self, "evidence_guard", None), "verified_count", 0) or 0),
            "owner_guard_rejected": int(getattr(getattr(self, "evidence_guard", None), "rejected_count", 0) or 0),
            "versions": versions,
            "folds": self.folds if final else self.folds[-200:],
            "publishes": self.publishes if final else self.publishes[-200:],
            "final": bool(final),
        }
        _write_json_atomic(self.status_path, doc)

    # -- main loop ----------------------------------------------------------
    def run(self) -> int:
        signal.signal(signal.SIGTERM, lambda *_a: self.stop.set())
        signal.signal(signal.SIGINT, lambda *_a: self.stop.set())
        self.build()
        print(
            f"[slot {self.slot} term {self.term}] pid={os.getpid()} host={self.pubkey.hex()[:12]} "
            f"shape={self.shape} owned={len(self.owned)}x{self.shape['layers']} experts", flush=True,
        )
        self.replay_journal()
        if self.restored:
            print(f"[slot {self.slot}] restored from checkpoint {self.restored}", flush=True)
        print(
            f"[slot {self.slot}] journal replay: {self.replayed_folds} folds in {self.replay_s:.2f}s "
            f"VmHWM={proc_status_bytes()['vm_hwm_bytes'] / 2**20:.1f} MiB", flush=True,
        )
        if not self._still_holder(force=True):
            print(f"[slot {self.slot}] not the holder at term {self.term}; exiting", flush=True)
            return 3
        self.journal.open_for_append()
        self._own_entry_base = int(self.journal._own_entries)
        if int(getattr(self.args, "checkpoint_every_folds", 0) or 0) > 0 or float(getattr(self.args, "checkpoint_every_s", 0) or 0) > 0:
            ck = self.checkpoint_on_taking_the_slot()
            if ck is not None:
                print(f"[slot {self.slot}] checkpoint on taking the slot {ck}", flush=True)
        if self.replica_policy is not None:
            self._start_replication()
            print(f"[slot {self.slot}] owner state replication on: {self.replica_policy} "
                  f"inherited in-sync hosts {[h.hex()[:12] for h in self._replica_inherited]}", flush=True)
        self.attach_relay()
        self.phase = "publishing"
        sent = self.publish_missing()
        print(f"[slot {self.slot}] published {sent} versions the relays lacked", flush=True)
        self.restated_heads = None
        if int(self.term) > 1:
            try:
                self.restated_heads = self.restate_inherited_heads()
            except Exception as exc:  # noqa: BLE001 - learners then ask for repair keyframes instead
                self.restated_heads = {"error": repr(exc)[:200]}
            print(f"[slot {self.slot}] inherited heads stated again at term {self.term}: {self.restated_heads}", flush=True)
        # Only now read the slot's mailbox.
        self.attach_controller()
        self.phase = "serving"
        self._write_status()
        print(f"[slot {self.slot}] READY relay={self.relay_endpoint} term={self.term} phase=serving", flush=True)
        last_status = time.monotonic()
        last_bump = time.monotonic()
        last_check = time.monotonic()
        t_serving = time.monotonic()
        try:
            one_at_a_time = int(getattr(self.args, "folds_per_pass", 0) or 0) > 0
            while not self.stop.is_set():
                folds_before = len(self.folds)
                try:
                    if one_at_a_time:
                        # A full pass can fold twice (its own fold phase, then the one inside the
                        # kit's poll).  Each fold is brought live and checkpointed before the next
                        # one starts: a fold that is journalled but not yet in a checkpoint is what
                        # a new holder has to replay.
                        self._keep_idle_experts_healthy()
                        self._release_due_windows()
                        self.controller._fold_ready_owner_evidence(completed_step=self.step)
                        if len(self.folds) > folds_before:
                            self._settle_and_checkpoint()
                        mid = len(self.folds)
                        self._keep_idle_experts_healthy()
                        self.controller._flush_state_batches(completed_step=self.step)
                        self.controller.poll(completed_step=self.step, mutate=True)
                        if len(self.folds) > mid:
                            self._settle_and_checkpoint()
                    else:
                        self._drive()
                except Exception as exc:  # noqa: BLE001
                    if self.stop.is_set():
                        break
                    print(f"[slot {self.slot}] controller error step={self.step}: {exc!r}", flush=True)
                    traceback.print_exc()
                now = time.monotonic()
                if len(self.folds) > folds_before:
                    self.release_bank_memory()
                if len(self.folds) > folds_before or now - last_bump >= self._idle_step_period(now - t_serving):
                    self.step += 1
                    last_bump = now
                if self._dirty and int(getattr(self.args, "folds_per_pass", 0) or 0) > 0:
                    self.settle()
                    if not self._checkpoints_on():
                        # No checkpoint will ever take these experts off the list: without this
                        # the list grows to every expert of the slot and each pass asks about all.
                        self._dirty.difference_update(self._settled_experts())
                if now - last_check >= 1.0:
                    last_check = now
                    if os.getppid() != self.parent_pid:
                        self.fenced = "host process is gone"
                        break
                    if not self._still_holder():
                        self.fenced = "slot moved or term changed"
                        break
                try:
                    ck = self.maybe_checkpoint()
                    if ck is not None:
                        print(f"[slot {self.slot}] checkpoint {ck}", flush=True)
                except Exception as exc:  # noqa: BLE001 - a failed checkpoint only lengthens a later takeover
                    print(f"[slot {self.slot}] checkpoint failed: {exc!r}", flush=True)
                    self._last_ckpt_mono = time.monotonic()
                if now - last_status >= float(self.args.status_period_s):
                    last_status = now
                    self._write_status()
                    self.release_bank_memory()
                time.sleep(0.02)
        finally:
            self.phase = "stopped"
            try:
                self._write_status(final=True)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            print(
                f"[slot {self.slot}] stopping fenced={self.fenced!r} folds={len(self.folds)} "
                f"VmHWM={proc_status_bytes()['vm_hwm_bytes'] / 2**20:.1f} MiB", flush=True,
            )
            for obj in (self.controller, self.mesh, self.conn):
                try:
                    if obj is not None:
                        obj.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                self.verifier.stop_cache()
            except Exception:  # noqa: BLE001
                pass
            if self.replicator is not None:
                self.replicator.stop()
            self.journal.close()
        return 0


# ------------------------------------------------------------------- host

def _host_main(args: argparse.Namespace) -> int:
    from nacl.signing import SigningKey

    from mesh.control.client import EtcdControlStore
    from mesh.runtime import expert_owner_hosts as OH
    from mesh.runtime.expert_owner_hosts import _load_run_object

    ro_path = Path(args.run_object)
    ro = _load_run_object(
        ro_path,
        root_pub_path=str(getattr(args, "root_pub", "") or ""),
        trust_root_sha256=str(getattr(args, "trust_root_sha256", "") or ""),
        work_dir=(getattr(args, "cluster_dir", "") or None),
        where="expert_owner_host:host",
    )
    OH.configure_tls_from_run_object(
        ro,
        work_dir=(getattr(args, "cluster_dir", "") or None),
        run_object_path=ro_path,
    )
    relay_ep = str(args.relay or "").strip()
    if not relay_ep:
        # the SEALED relay list first (the run object was verified under the pinned root key above); the
        # ceremony's unsealed record only for a run object that lists none
        relay_ep = OH.first_sealed_relay_endpoint(ro) or OH.first_relay_endpoint_of_work_dir(
            getattr(args, "cluster_dir", "") or None, ro_path)
    if not relay_ep:
        raise SystemExit(
            "REFUSED_EMPTY_RELAY: --relay is empty, the run object seals no relay address and no "
            "cluster_info.json with one was found (pass --relay <host:port>)"
        )
    args.relay = relay_ep
    pol = OH.owner_hosting_policy(ro)
    if pol is None:
        raise SystemExit("the sealed expert profile does not select trusted owner hosts")
    run_id = str(ro["run_id"])
    seed = load_or_create_host_seed(Path(args.host_key_dir))
    pubkey = bytes(SigningKey(seed).verify_key)
    store = EtcdControlStore([e for e in str(args.etcd).split(",") if e])
    from mesh.control.client import follow_members_if_sealed
    follow_members_if_sealed(store, ro)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    status_path = work_dir / "host.status.json"
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_a: stop.set())
    signal.signal(signal.SIGINT, lambda *_a: stop.set())
    liveness = OH.HostLiveness(
        store, run_id=run_id, host_seed=seed, lease_s=float(pol.owner_host_lease_s), relay_endpoint=str(args.relay),
    ).start()
    from mesh.runtime import expert_owner_host_replica as _replica

    try:
        replica_policy = _replica.replica_policy_of_run_object(ro)
    except ValueError as exc:
        raise SystemExit(f"sealed owner state replication refused: {exc}") from None
    receiver = None
    endpoint_lease = None
    if replica_policy is not None:
        listen = str(getattr(args, "replica_listen", "") or "")
        if not listen:
            raise SystemExit(
                "REFUSED_NO_REPLICA_LISTEN: the sealed expert profile replicates owner state: start the owner host "
                "with --replica-listen <address:port> (the address the other owner hosts reach over the private network)")
        receiver = _replica.ReplicaReceiver(
            store=store, run_object=ro, host_seed=seed, state_dir=Path(args.state_dir),
            slots=int(pol.owner_host_slots), listen=listen).start()
        advertise = str(getattr(args, "replica_advertise", "") or "") or f"{listen.rpartition(':')[0]}:{receiver.port}"
        endpoint_lease = _replica.EndpointLease(
            store, run_id=run_id, host_seed=seed, endpoint=advertise, lease_s=float(pol.owner_host_lease_s)).start()
        print(f"[owner-host {pubkey.hex()[:12]}] owner state receiver at {advertise}", flush=True)
    print(f"[owner-host {pubkey.hex()[:12]}] pid={os.getpid()} slots={pol.owner_host_slots} live", flush=True)
    workers: dict[int, tuple[int, subprocess.Popen, Any]] = {}
    # Compactions of the slots this host stands by for (journal-only replication): slot -> (process, log, start).
    compactors: dict[int, tuple[subprocess.Popen, Any, float]] = {}
    compacted_at: dict[int, tuple[int, float]] = {}          # slot -> (records received when last started, when)
    compaction_log: list[dict[str, Any]] = []
    compacting_on = (receiver is not None and int(replica_policy.ckpt_every) == 0
                     and int(getattr(args, "replica_compactors", 0) or 0) > 0)

    seed_queue_on = receiver is not None and int(replica_policy.ckpt_every) == 0
    seed_turns: dict[str, Any] = {}
    if seed_queue_on:
        import shutil as _shutil

        _shutil.rmtree(work_dir / "first_copies", ignore_errors=True)      # turns of an earlier host process

    def _end_compactor(s: int) -> None:
        got = compactors.pop(s, None)
        if got is None:
            return
        proc, fh, _t0 = got
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=20)
        fh.close()

    slots_below = int(args.slots_below)
    try:
        while not stop.is_set():
            try:
                cur = OH.read_map(store, ro, int(pol.owner_host_slots))
                mine = {
                    s: cur.holder(s)[1] for s in cur.slots_of(pubkey)
                    if not slots_below or s < slots_below
                }
            except Exception as exc:  # noqa: BLE001
                print(f"[owner-host] map read failed: {exc!r}", flush=True)
                mine = None
            if mine is not None:
                for s in list(workers):
                    term, proc, fh = workers[s]
                    if s not in mine or mine[s] != term or proc.poll() is not None:
                        if proc.poll() is None:
                            proc.terminate()
                        else:
                            print(f"[owner-host] slot {s} worker exited rc={proc.returncode}", flush=True)
                        try:
                            proc.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        fh.close()
                        workers.pop(s, None)
                for s, term in sorted(mine.items()):
                    if s in workers:
                        continue
                    log_path = work_dir / f"slot_{s:04d}.log"
                    if receiver is not None:
                        # No link of an earlier holder writes into the slot's directory from here on,
                        # and no compaction of this host does.
                        _end_compactor(s)
                        receiver.fence(s, term)
                    fh = open(log_path, "ab")
                    cmd = [
                        sys.executable, "-u", "-m", str(args.slot_worker_module), "slot",
                        "--slot", str(s), "--term", str(term),
                        "--run-object", str(args.run_object), "--etcd", str(args.etcd),
                        "--relay", str(args.relay), "--relay-region", str(args.relay_region),
                        "--host-key-dir", str(args.host_key_dir), "--state-dir", str(args.state_dir),
                        "--work-dir", str(work_dir), "--threads", str(args.threads),
                        "--status-period-s", str(args.status_period_s),
                        "--checkpoint-every-folds", str(args.checkpoint_every_folds),
                        "--checkpoint-every-s", str(args.checkpoint_every_s),
                        "--journal-history", str(args.journal_history),
                        "--merge", str(args.merge), "--folds-per-pass", str(args.folds_per_pass),
                        "--bank-memory", str(getattr(args, "bank_memory", DEFAULT_BANK_MEMORY)),
                    ] + (["--genesis-bank", str(args.genesis_bank)] if str(args.genesis_bank) else []) \
                      + (["--cluster-dir", str(args.cluster_dir)] if str(getattr(args, "cluster_dir", "") or "") else []) \
                      + (["--root-pub", str(args.root_pub)] if str(getattr(args, "root_pub", "") or "") else []) \
                      + (["--trust-root-sha256", str(args.trust_root_sha256)] if str(getattr(args, "trust_root_sha256", "") or "") else []) \
                      + (["--replica-seed-queue", str(work_dir / "first_copies")] if seed_queue_on else [])
                    proc = subprocess.Popen(
                        cmd, stdout=fh, stderr=subprocess.STDOUT,
                        env=slot_worker_env(os.environ, allocator=str(getattr(args, "allocator", "keep"))),
                    )
                    workers[s] = (term, proc, fh)
                    print(f"[owner-host] slot {s} term {term}: worker pid {proc.pid}", flush=True)
            if seed_queue_on:
                seed_turns = _replica.grant_seed_turns(
                    work_dir / "first_copies", [s for s, (_t, p, _f) in workers.items() if p.poll() is None],
                    int(getattr(args, "replica_first_copies", 2) or 2))
            if compacting_on and mine is not None:
                for s in list(compactors):
                    proc, fh, t0 = compactors[s]
                    if proc.poll() is not None:
                        fh.close()
                        compactors.pop(s)
                        try:
                            res = json.loads((work_dir / "compact" / f"compact_slot_{s:04d}.status.json").read_text())
                        except (OSError, ValueError):
                            res = {"slot": s, "phase": "unreadable"}
                        res.update(rc=proc.returncode, wall_s=round(time.monotonic() - t0, 2))
                        res.pop("restored", None)
                        compaction_log.append(res)
                        del compaction_log[:-400]
                rstat = receiver.status()["slots"]
                due: list[tuple[float, int, int, int]] = []
                for key, st in rstat.items():
                    s = int(key)
                    if s in mine or s in workers or s in compactors:
                        continue
                    try:
                        holder_term = int(cur.holder(s)[1])
                    except Exception:  # noqa: BLE001
                        continue
                    if int(st.get("term", -1)) != holder_term:
                        continue
                    seen, when = compacted_at.get(s, (0, 0.0))
                    new = int(st.get("appends", 0)) - seen
                    if new <= 0:
                        continue
                    first_new = when or float(st.get("connected_ts", time.time()))
                    if new >= int(args.replica_compact_records) or time.time() - first_new >= float(args.replica_compact_s):
                        due.append((-new, s, holder_term, int(st.get("appends", 0))))
                for _neg, s, holder_term, appends in sorted(due):
                    if len(compactors) >= int(args.replica_compactors):
                        break
                    (work_dir / "compact").mkdir(exist_ok=True)
                    fh = open(work_dir / "compact" / f"slot_{s:04d}.log", "ab")
                    cmd = [
                        sys.executable, "-u", "-m", str(args.slot_worker_module), "compact",
                        "--slot", str(s), "--term", str(holder_term),
                        "--run-object", str(args.run_object), "--etcd", str(args.etcd),
                        "--relay", str(args.relay), "--relay-region", str(args.relay_region),
                        "--host-key-dir", str(args.host_key_dir), "--state-dir", str(args.state_dir),
                        "--work-dir", str(work_dir / "compact"), "--threads", str(args.threads),
                        # what this host keeps of a journal as holder it keeps as standby: an auditor
                        # who recomputes every fold reads the journal of whichever host holds the slot
                        "--journal-history", str(args.journal_history),
                        "--merge", str(args.merge), "--folds-per-pass", str(args.folds_per_pass),
                        "--bank-memory", str(getattr(args, "bank_memory", DEFAULT_BANK_MEMORY)),
                    ] + (["--genesis-bank", str(args.genesis_bank)] if str(args.genesis_bank) else []) \
                      + (["--cluster-dir", str(args.cluster_dir)] if str(getattr(args, "cluster_dir", "") or "") else []) \
                      + (["--root-pub", str(args.root_pub)] if str(getattr(args, "root_pub", "") or "") else []) \
                      + (["--trust-root-sha256", str(args.trust_root_sha256)] if str(getattr(args, "trust_root_sha256", "") or "") else [])
                    _nice = max(0, int(getattr(args, "replica_compact_nice", 10) or 0))
                    proc = subprocess.Popen(
                        cmd, stdout=fh, stderr=subprocess.STDOUT,
                        env=slot_worker_env(os.environ, allocator=str(getattr(args, "allocator", "keep"))),
                        preexec_fn=(lambda n=_nice: os.nice(n)) if _nice else None,
                    )
                    compactors[s] = (proc, fh, time.monotonic())
                    compacted_at[s] = (appends, time.time())
            _write_json_atomic(status_path, {
                "pid": os.getpid(), "host_pubkey": pubkey.hex(), "ts": time.time(),
                **({"compactions": compaction_log[-100:], "compacting_now": sorted(compactors)} if compacting_on else {}),
                **(seed_turns if seed_queue_on else {}),
                "liveness_renewals": liveness.renewals, "liveness_failures": liveness.failures,
                "workers": {str(s): {"term": t, "pid": p.pid, "alive": p.poll() is None} for s, (t, p, _f) in workers.items()},
                **({"replica_receiver": receiver.status()} if receiver is not None else {}),
            })
            stop.wait(0.5)
    finally:
        for s, (_term, proc, fh) in workers.items():
            if proc.poll() is None:
                proc.terminate()
        for s, (_term, proc, fh) in workers.items():
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            fh.close()
        for s in list(compactors):
            _end_compactor(s)
        if endpoint_lease is not None:
            endpoint_lease.stop(revoke=True)
        if receiver is not None:
            receiver.stop()
        liveness.stop(revoke=True)
    return 0


def main(argv: Sequence[str] | None = None, *, worker_cls=None) -> int:
    ap = argparse.ArgumentParser(description="Expert owner host (trusted, operator-run)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--run-object", required=True)
        p.add_argument("--etcd", required=True, help="comma-separated control store endpoints")
        p.add_argument("--relay", default="", help="relay endpoint this host uses (defaults to first sealed relay)")
        p.add_argument("--relay-region", default="r0")
        p.add_argument("--cluster-dir", default="", help="cluster work directory containing prep_info.json / cluster_info.json")
        p.add_argument("--root-pub", default="", help="operator-provisioned root.pub strictly outside the work tree")
        p.add_argument("--trust-root-sha256", default="", help="pinned 64-hex SHA-256 fingerprint of root.pub")
        p.add_argument("--host-key-dir", required=True)
        p.add_argument("--state-dir", required=True, help="durable storage every owner host can reach")
        p.add_argument("--work-dir", required=True)
        p.add_argument("--threads", type=int, default=1)
        p.add_argument("--status-period-s", type=float, default=2.0)
        p.add_argument("--checkpoint-every-folds", type=int, default=4,
                       help="write a slot checkpoint after this many folds (0 = not by count)")
        p.add_argument("--checkpoint-every-s", type=float, default=30.0,
                       help="write a slot checkpoint when folds are this many seconds old (0 = not by time)")
        p.add_argument("--folds-per-pass", type=int, default=1,
                       help="experts one fold pass may fold before the worker advances its step and checkpoints "
                            "(0 = every ready expert, as before)")
        p.add_argument("--genesis-bank", default="",
                       help="directory of the run's first expert versions (mesh/runtime/expert_owner_host_genesis.py); "
                            "required when the sealed profile names one, refused when it names none")
        p.add_argument("--merge", choices=("kit", "stream"), default=DEFAULT_MERGE,
                       help="stream (the default): merge a fold's contributors one at a time, bit-identical to the "
                            "kit's merge (mesh/runtime/expert_owner_host_merge.py), with far less memory per fold; "
                            "kit: the kit's own merge")
        p.add_argument("--bank-memory", choices=("mapped", "resident"), default=DEFAULT_BANK_MEMORY,
                       help="where the masters and codes of a slot's experts live: 'mapped' (files under --work-dir, "
                            "released after every fold: an idle expert costs no process memory) or 'resident' (the "
                            "process's memory, as before).  The same fold results, bit for bit")
        p.add_argument("--allocator", choices=("keep", "default"), default="keep",
                       help="keep (the default, Linux): slot workers keep large buffers instead of mapping and "
                            "unmapping one per temporary, which halves a fold's processor time on x86_64 Linux; "
                            "the worker then keeps its high-water memory.  default: the C library's own settings")
        p.add_argument("--replica-journal-keep-mb", type=int, default=2048,
                       help="sealed journal-only replication: megabytes of journal files a holder keeps a slot after "
                            "its own checkpoint covers them, for a standby that was away")
        p.add_argument("--journal-history", choices=("drop", "keep", "verified"), default="drop",
                       help="keep: never delete journal files a checkpoint covers (an auditor recomputing every fold needs "
                            "them).  verified: delete one only when the independent check has stated every version in it "
                            "verified and every in-sync standby has compacted past it (expert_owner_host_verified.py); "
                            "with no statement nothing is deleted")

    h = sub.add_parser("host", help="keep this host live and run a worker per slot the map gives it")
    common(h)
    h.add_argument("--slot-worker-module", default="mesh.runtime.expert_owner_host",
                   help="module run for each slot worker (proofs substitute a deliberately faulty owner)")
    h.add_argument("--replica-listen", default="",
                   help="address:port of this host's owner state receiver (required when the sealed profile "
                        "replicates owner state; port 0: any free port)")
    h.add_argument("--replica-advertise", default="",
                   help="address:port the other owner hosts dial for it (default: the listen address)")
    h.add_argument("--replica-first-copies", type=int, default=2,
                   help="sealed journal-only replication: first copies of slots to new standbys this host sends at "
                        "once (the slots that folded most recently first); each runs at the link's speed")
    h.add_argument("--replica-compactors", type=int, default=2,
                   help="sealed journal-only replication: compactions of stood-by slots this host runs at once (0: none)")
    h.add_argument("--replica-compact-records", type=int, default=32,
                   help="compact a stood-by slot once this many journal records arrived since its last compaction "
                        "(a pass builds the whole slot: seldom is cheaper; a takeover replays what is not compacted)")
    h.add_argument("--replica-compact-nice", type=int, default=10,
                   help="niceness of a compaction: it is the one load of an owner host that can wait")
    h.add_argument("--replica-compact-s", type=float, default=120.0,
                   help="... or once its oldest uncompacted record is this many seconds old")
    h.add_argument("--slots-below", type=int, default=0,
                   help="measurement aid: run workers only for assigned slots numbered below this (0 = all)")
    s = sub.add_parser("slot", help="one slot's worker (started by the host process)")
    common(s)
    s.add_argument("--slot", type=int, required=True)
    s.add_argument("--term", type=int, required=True)
    s.add_argument("--replay-fold-timeout-s", type=float, default=300.0)
    s.add_argument("--takeover-fast-clock-s", type=float, default=60.0,
                   help="a holder that took a slot over counts the kit's idle steps once a second for this long (0: never)")
    s.add_argument("--replica-seed-queue", default="",
                   help="directory in which this worker asks its host for a turn to make a standby's first copy")
    s.add_argument("--refused-wait-s", type=float, default=10.0,
                   help="a worker that must not serve the slot from this host's directory waits this long before it ends")
    c = sub.add_parser("compact", help="a standby's host brings its copy of one slot forward (started by the host process)")
    common(c)
    c.add_argument("--slot", type=int, required=True)
    c.add_argument("--term", type=int, required=True)
    c.add_argument("--replay-fold-timeout-s", type=float, default=300.0)
    k = sub.add_parser("keygen", help="create the host key and print its public key")
    k.add_argument("--host-key-dir", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "keygen":
        from nacl.signing import SigningKey

        print(bytes(SigningKey(load_or_create_host_seed(Path(args.host_key_dir))).verify_key).hex())
        return 0
    if args.cmd == "host":
        return _host_main(args)
    if args.cmd == "compact":
        return (worker_cls or SlotWorker)(args).compact()
    return (worker_cls or SlotWorker)(args).run()


if __name__ == "__main__":
    sys.exit(main())
