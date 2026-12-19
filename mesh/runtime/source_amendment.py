"""Source amendments: authenticated hot patches of a SEALED launch.

USER directive (2026-09-12): "we must be able to patch prod live and use new
hashes, yes, unquestionably." A sealed launch pins ONE source hash in its
immutable plan (``plan['source_sha256']``); until now the only way to run a
fix was a new launch. This module adds the second half of the contract, the
reviewer's design (2026-09-12, six points):

* The plan stays IMMUTABLE. Amendments live in a separate, append-only,
  authenticated ledger (``<launch>/amendments/ledger.jsonl`` on the
  coordinator; delivered to hosts as ``amendments.json``). Every entry is
  bound to the plan digest, its parent source hash, a sequence number, the
  sealed release manifest it authorizes and a compatibility contract, and
  carries an HMAC signature under the launch trust secret (the same key the
  terminal-export records use). A host verifies the whole chain before
  honouring anything; an unverifiable ledger authorizes NOTHING.
* An amendment authorizes a PARTICULAR deployment: the release's source hash
  for an explicit node list and role set. Authorizing a repair of n16 never
  implicitly authorizes every box to run it. Owners are refused until the
  owner rolling-restart drill exists (first delivery = learner patch path).
* The compatibility contract names the class (``box-local`` or
  ``fleet-protocol``), the touched files and an operator attestation that
  persisted local state and failure semantics were reviewed against the OLD
  coordinator and relay readers. The file classification is a review aid,
  never proof. A ``fleet-protocol`` amendment can be recorded but is never
  ACTIVE on a live launch: it needs a restart.
* Rollback = a signed REVOCATION entry: the revoked hash is refused at every
  later boot; processes already running are named for restart (the tool
  prints them); terms and assignment fencing are untouched (monotonic).
* Receipt namespace: every process reports the hash it runs in its join
  receipt, validated against the ledger by the coordinator.

Consumers: ``start_line.validate_environment`` (trainer entry + post-warmup
guard), ``join_admission.validate_join_host`` / ``validate_join_receipt``
(coordinator), ``ops/fleet/join_node.py`` (wrapper generation for a patched
node), ``ops/fleet/join_admission.py`` (delivery), ``ops/fleet/source_amendment.py``
(the operator tool). Nothing here ever contacts a host.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import time

SCHEMA = "source_amendment:1"
REVOCATION_SCHEMA = "source_revocation:1"
DOCUMENT_SCHEMA = "source_amendments:1"
AUTH_DOMAIN = "parallax-source-amendment-v1"
LEDGER_DIR = "amendments"
LEDGER_NAME = "ledger.jsonl"
LOCK_NAME = ".lock"
DOCUMENT_NAME = "amendments.json"
HEAD_NAME = "amendments.head.json"   # a host's durable highest-observed ledger head (replay protection)
HEAD_LOCK_NAME = "amendments.head.lock"
ASSIGNMENT_MAX_AGE_S = 1800.0        # live ownership older than this is UNKNOWN, never "no owners"
COMPAT_CLASSES = ("box-local", "fleet-protocol")
AMENDABLE_ROLES = ("learner", "standby")   # owners: after their own rolling-restart drill

# Paths whose change means the OLD coordinator / relay / peer readers may see
# different protocol or persisted-state semantics: never box-local. A review
# aid (the operator's attestation still covers state semantics), not proof.
PROTOCOL_PREFIXES = (
    "mesh/runtime/backbone/", "mesh/runtime/trunk_syncer/", "mesh/runtime/start_line.py",
    "mesh/runtime/join_admission.py", "mesh/runtime/join_boot.py", "mesh/runtime/join_hydration.py",
    "mesh/runtime/model_export_final.py", "mesh/runtime/terminal_export_driver.py", "mesh/runtime/terminal_epoch.py",
    "mesh/runtime/owner_assignment.py", "mesh/runtime/failover_profile.py", "mesh/runtime/source_amendment.py",
    "mesh/runtime/promotion_relay.py", "mesh/runtime/checkpoint_authority.py", "mesh/runtime/fleet_generation.py",
    "mesh/data/shard_authority.py", "mesh/data/dynamic_shards.py",
    "ops/fleet/owner_failover.py", "ops/fleet/start_line.py", "ops/fleet/join_admission.py",
    "ops/fleet/model_save.py", "ops/fleet/data_authority_release.py",
)


class AmendmentError(ValueError):
    pass


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def trust_secret() -> bytes:
    from mesh.runtime.model_export_final import _trust_secret
    return _trust_secret()


def _is_sha(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def sign_entry(entry: dict, secret: bytes | None = None) -> dict:
    """Return ``entry`` with its ``signature`` (HMAC-SHA256 under the launch
    trust secret over the canonical entry without the signature)."""
    secret = trust_secret() if secret is None else secret
    body = {k: v for k, v in entry.items() if k != "signature"}
    signature = hmac.new(secret, AUTH_DOMAIN.encode() + b"\n" + _canonical(body), hashlib.sha256).hexdigest()
    return dict(body, signature=signature)


def verify_signature(entry: dict, secret: bytes) -> bool:
    if not isinstance(entry, dict) or not isinstance(entry.get("signature"), str):
        return False
    body = {k: v for k, v in entry.items() if k != "signature"}
    expected = hmac.new(secret, AUTH_DOMAIN.encode() + b"\n" + _canonical(body), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, entry["signature"])


def entry_sha256(entry: dict) -> str:
    """Hash of a SIGNED entry (canonical, signature included): the value the
    next entry binds as ``previous_entry_sha256`` (explicit history)."""
    return _sha(entry)


def amendment_entry(*, plan, sequence, parent_source_sha256, source_sha256, release_manifest_sha256, deployment_name,
                    nodes, roles, compat_class, touched_files, attestation, reason, previous_entry_sha256,
                    rollback_contract, created_at=None, owner_rolling=False):
    """An UNSIGNED amendment entry (validated); ``sign_entry`` seals it.
    ``previous_entry_sha256``: the ledger head (plan digest for the first
    entry). ``rollback_contract``: the operator's written statement of how
    the OLD binary reads state the patch wrote (revocation is not state
    rollback) -- a declared read-compatible contract or a recovery procedure.

    ``owner_rolling`` (WP E, 2026-09-12): plan OWNERS may be named in
    ``nodes`` -- still only for the learner/standby ROLES. The hash is
    honoured on such a box exactly when it boots as a learner through the
    join door AFTER a planned handoff vacated its block
    (``ops/fleet/rolling_amend.py``): the ledger never authorizes owner
    duties under an amended hash (``roles`` cannot contain ``owner``), so
    the ownership path is exercised only by the handoff. The entry records
    ``authorized.owner_rolling: true``; older verifiers ignore the key."""
    from mesh.runtime.start_line import digest, validate_plan
    validate_plan(plan)
    if not _is_sha(previous_entry_sha256):
        raise AmendmentError("previous_entry_sha256 must be the ledger head hash (plan digest for the first entry)")
    if not isinstance(rollback_contract, str) or len(rollback_contract.strip()) < 16:
        raise AmendmentError("an amendment needs a rollback contract (>= 16 chars): how the old binary reads state the patch wrote, or the recovery procedure")
    if compat_class not in COMPAT_CLASSES:
        raise AmendmentError(f"compat class must be one of {COMPAT_CLASSES}")
    if not _is_sha(source_sha256) or not _is_sha(parent_source_sha256) or not _is_sha(release_manifest_sha256):
        raise AmendmentError("amendment hashes must be 64-hex sha256 digests")
    if source_sha256 == plan["source_sha256"] or source_sha256 == parent_source_sha256:
        raise AmendmentError("an amendment must introduce a NEW source hash")
    nodes = sorted({int(n) for n in nodes})
    if not nodes or any(n < 0 for n in nodes):
        raise AmendmentError("an amendment authorizes an explicit, non-empty node list")
    roles = sorted({str(r) for r in roles})
    if not roles or any(r not in AMENDABLE_ROLES for r in roles):
        raise AmendmentError(f"amendment roles must be a non-empty subset of {AMENDABLE_ROLES} (owners need their own drill)")
    plan_owners = sorted(n for n in nodes if (plan["members"].get(str(n)) or {}).get("role") == "owner")
    if plan_owners and not owner_rolling:
        raise AmendmentError(f"nodes {plan_owners} are plan OWNERS: an owner runs an amended hash only as a learner after a "
                             "planned handoff vacated its block (stage with owner_rolling / --owner-rolling and roll it "
                             "with ops/fleet/rolling_amend.py)")
    if not isinstance(attestation, str) or len(attestation.strip()) < 16:
        raise AmendmentError("an amendment needs an operator attestation (>= 16 chars) covering persisted state and failure semantics")
    touched = sorted({str(f) for f in touched_files})
    authorized = {"nodes": nodes, "roles": roles}
    if owner_rolling:
        authorized["owner_rolling"] = True
    return {
        "schema": SCHEMA, "kind": "amendment", "sequence": int(sequence),
        "plan_sha256": digest(plan), "launch_id": plan["launch_id"], "generation": plan["generation"], "run_id": plan["run_id"],
        "previous_entry_sha256": previous_entry_sha256,
        "parent_source_sha256": parent_source_sha256, "source_sha256": source_sha256,
        "release_manifest_sha256": release_manifest_sha256, "deployment_name": str(deployment_name),
        "authorized": authorized,
        "compat": {"class": compat_class, "touched_files": touched, "attestation": attestation.strip(),
                   "rollback": rollback_contract.strip()},
        "active": compat_class == "box-local",
        "reason": str(reason or "").strip(), "created_at": float(created_at if created_at is not None else time.time()),
    }


def revocation_entry(*, plan, sequence, revokes, reason, previous_entry_sha256, created_at=None):
    from mesh.runtime.start_line import digest, validate_plan
    validate_plan(plan)
    if not _is_sha(previous_entry_sha256):
        raise AmendmentError("previous_entry_sha256 must be the ledger head hash")
    return {
        "schema": REVOCATION_SCHEMA, "kind": "revocation", "sequence": int(sequence), "plan_sha256": digest(plan),
        "launch_id": plan["launch_id"], "generation": plan["generation"], "run_id": plan["run_id"],
        "previous_entry_sha256": previous_entry_sha256,
        "revokes": int(revokes), "reason": str(reason or "").strip(),
        "created_at": float(created_at if created_at is not None else time.time()),
    }


def _slot_holders(document: dict) -> set[int]:
    mapping = document.get("checkpoint_slot_to_node") or {}
    retired = {int(s) for s in (document.get("retired_slots") or [])}
    pairs = mapping.items() if isinstance(mapping, dict) else [(p[0], p[1]) for p in mapping]
    return {int(node) for slot, node in pairs if int(slot) not in retired}


def delivered_assignment_holders(document) -> set[int]:
    """Nodes holding or PENDING to hold a checkpoint slot per a DELIVERED
    ``owner_assignment.json`` (``{'active': record|None, 'pending': record|None,
    ...}``) or a bare record. Raises AmendmentError when the document has no
    active mapping (unknown ownership is never "no owners"). Used by the
    vacated-owner join checks (box preflight, admitter): a plan OWNER may
    re-enter the join door as a learner only when this set excludes it."""
    if not isinstance(document, dict):
        raise AmendmentError("assignment document is not a mapping")
    active = document.get("active") if "active" in document else document
    if not isinstance(active, dict) or "checkpoint_slot_to_node" not in active:
        raise AmendmentError("assignment document lacks an active mapping")
    holders = _slot_holders(active)
    pending = document.get("pending")
    if isinstance(pending, dict) and pending.get("checkpoint_slot_to_node"):
        holders |= _slot_holders(pending)
    return holders


def _record_holders(payload) -> set[int]:
    """Holders of a persisted OwnerAssignment payload, parsed with the real
    record class (structural validation) and read from its own mapping."""
    from mesh.runtime.owner_assignment import OwnerAssignment
    record = OwnerAssignment.from_json_dict(payload)
    return _slot_holders(record.to_json_dict()), record


def live_owner_nodes(launch_dir, *, max_age_s: float = ASSIGNMENT_MAX_AGE_S, now=None) -> set[int]:
    """Nodes that CURRENTLY hold (or are PENDING to hold) a checkpoint slot
    per a VALIDATED, FRESH live owner assignment. The immutable plan's roles
    are stale once a learner has adopted a block, so this is the only owner
    exclusion that counts. Unknown ownership is an ERROR, never "no owners"
    (reviewer 2026-09-12): a missing, unparsable or stale record raises
    AmendmentError and the caller refuses staging / admission.

    Coordinator host: ``failover/assignment_last_good.json`` is the failover
    coordinator's cache ``{active, pending, read_at}`` (ops/fleet/owner_failover
    ``_read_assignment``; no digest field). Freshness = its ``read_at``; the
    coordinator's ``status.json`` must be fresh, must not report the
    assignment unavailable / mismatched, and its ``assignment_digest`` must
    equal the RECOMPUTED digest of the cached active record (the producer's
    real format, reviewer 2026-09-12). Delivered host copy:
    ``owner_assignment.json`` is the raw active record; its file age is the
    freshness."""
    launch_dir = Path(launch_dir)
    now = time.time() if now is None else float(now)
    last_good = launch_dir / "failover" / "assignment_last_good.json"
    delivered = launch_dir / "owner_assignment.json"
    if last_good.exists():
        try:
            doc = json.loads(last_good.read_text())
            status = json.loads((launch_dir / "status.json").read_text())
        except (OSError, ValueError) as exc:
            raise AmendmentError(f"live ownership unknown: {type(exc).__name__}: {str(exc)[:120]}") from exc
        if not isinstance(doc, dict) or not isinstance(doc.get("active"), dict):
            raise AmendmentError("live ownership unknown: last-good assignment cache has no active record")
        read_at = float(doc.get("read_at") or 0.0)
        if now - read_at > max_age_s:
            raise AmendmentError(f"live ownership unknown: last-good assignment was read {int(now - read_at)} s ago (max {int(max_age_s)})")
        checked = float(status.get("checked_at") or 0.0)
        if now - checked > max_age_s:
            raise AmendmentError(f"live ownership unknown: coordinator status is {int(now - checked)} s old (max {int(max_age_s)})")
        if str(status.get("phase", "")).startswith("assignment_") or status.get("assignment_fresh") is False:
            raise AmendmentError(f"live ownership unknown: coordinator reports {status.get('phase')!r} (assignment_fresh={status.get('assignment_fresh')})")
        try:
            owners, record = _record_holders(doc["active"])
        except Exception as exc:  # noqa: BLE001 - any structural defect = unknown
            raise AmendmentError(f"live ownership unknown: active record invalid: {type(exc).__name__}: {str(exc)[:120]}") from exc
        if not status.get("assignment_digest") or record.digest() != status.get("assignment_digest"):
            raise AmendmentError("live ownership unknown: cached assignment digest differs from the coordinator's current view")
        pending = doc.get("pending")
        if isinstance(pending, dict):
            try:
                pending_owners, _ = _record_holders(pending)
            except Exception as exc:  # noqa: BLE001
                raise AmendmentError(f"live ownership unknown: pending record invalid: {type(exc).__name__}") from exc
            owners |= pending_owners
        return owners
    if delivered.exists():
        try:
            doc = json.loads(delivered.read_text())
            age = now - delivered.stat().st_mtime
        except (OSError, ValueError) as exc:
            raise AmendmentError(f"live ownership unknown: {type(exc).__name__}: {str(exc)[:120]}") from exc
        if age > max_age_s:
            raise AmendmentError(f"live ownership unknown: delivered assignment is {int(age)} s old (max {int(max_age_s)})")
        active = doc.get("active") if isinstance(doc.get("active"), dict) else doc
        if not isinstance(active, dict) or "checkpoint_slot_to_node" not in active:
            raise AmendmentError("live ownership unknown: assignment record lacks an active mapping")
        owners = _slot_holders(active)
        pending = doc.get("pending")
        if isinstance(pending, dict) and pending.get("checkpoint_slot_to_node"):
            owners |= _slot_holders(pending)
        return owners
    raise AmendmentError("live ownership unknown: no assignment record in the launch directory")


class Ledger:
    """The verified amendment chain of ONE launch."""

    def __init__(self, plan, entries, *, verified=True):
        self.plan = plan
        self.entries = list(entries)
        self.verified = bool(verified)

    # -- construction -----------------------------------------------------
    @classmethod
    def verify_entries(cls, plan, entries, secret: bytes) -> "Ledger":
        """Verify signatures, plan binding, sequence continuity and the parent
        chain; raise AmendmentError on the FIRST defect (nothing is trusted)."""
        from mesh.runtime.start_line import digest
        plan_hash = digest(plan)
        known = {plan["source_sha256"]}
        by_sequence = {}
        head = plan_hash
        for index, entry in enumerate(entries):
            if not verify_signature(entry, secret):
                raise AmendmentError(f"amendment ledger entry {index} has an invalid signature")
            if entry.get("plan_sha256") != plan_hash or entry.get("launch_id") != plan["launch_id"]:
                raise AmendmentError(f"amendment ledger entry {index} belongs to another launch plan")
            if entry.get("sequence") != index + 1:
                raise AmendmentError(f"amendment ledger sequence gap at entry {index}")
            if entry.get("previous_entry_sha256") != head:
                raise AmendmentError(f"amendment ledger entry {index} does not bind the preceding entry (history fork)")
            head = entry_sha256(entry)
            kind = entry.get("kind")
            if kind == "amendment":
                if entry.get("schema") != SCHEMA:
                    raise AmendmentError("amendment schema mismatch")
                if entry.get("parent_source_sha256") not in known:
                    raise AmendmentError(f"amendment {entry['sequence']} names an unknown parent source hash")
                if not _is_sha(entry.get("source_sha256")) or entry["source_sha256"] in known:
                    raise AmendmentError(f"amendment {entry['sequence']} does not introduce a new source hash")
                if entry.get("compat", {}).get("class") not in COMPAT_CLASSES:
                    raise AmendmentError(f"amendment {entry['sequence']} has an unknown compat class")
                if entry.get("active") and entry["compat"]["class"] != "box-local":
                    raise AmendmentError(f"amendment {entry['sequence']} is active with a non box-local class")
                known.add(entry["source_sha256"])
            elif kind == "revocation":
                if entry.get("schema") != REVOCATION_SCHEMA:
                    raise AmendmentError("revocation schema mismatch")
                target = by_sequence.get(entry.get("revokes"))
                if target is None or target.get("kind") != "amendment":
                    raise AmendmentError(f"revocation {entry['sequence']} names no earlier amendment")
            else:
                raise AmendmentError(f"amendment ledger entry {index} has an unknown kind")
            by_sequence[entry["sequence"]] = entry
        return cls(plan, entries, verified=True)

    @staticmethod
    def _read_lines(path: Path, *, repair: bool = False) -> list[dict]:
        """Parse the ledger file. A torn FINAL line (an append that died -- or
        is still in flight -- before its newline/fsync) was never
        acknowledged: an ordinary reader IGNORES it and never touches the
        file (reviewer 2026-09-12: a reader must not truncate an active
        writer's work); only ``transaction`` (holding the exclusive writer
        lock) passes ``repair=True`` and truncates it after re-reading under
        that lock. A torn middle line is corruption and refuses the ledger."""
        raw = path.read_bytes()
        lines = raw.split(b"\n")
        if lines and lines[-1] == b"":
            lines.pop()
        entries = []
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except ValueError:
                if index == len(lines) - 1 and not raw.endswith(b"\n"):
                    if repair:
                        cut = raw.rfind(b"\n") + 1
                        with path.open("r+b") as fh:
                            fh.truncate(cut); fh.flush(); os.fsync(fh.fileno())
                    break
                raise AmendmentError(f"amendment ledger line {index} is corrupt")
        return entries

    @classmethod
    def load(cls, launch_dir, plan, secret: bytes | None = None) -> "Ledger":
        """The coordinator-side ledger (``<launch>/amendments/ledger.jsonl``);
        absent = an empty, verified ledger. Read-only: never repairs."""
        path = Path(launch_dir) / LEDGER_DIR / LEDGER_NAME
        if not path.exists():
            return cls(plan, [], verified=True)
        return cls.verify_entries(plan, cls._read_lines(path, repair=False), trust_secret() if secret is None else secret)

    @classmethod
    @contextlib.contextmanager
    def transaction(cls, launch_dir, plan, secret: bytes | None = None):
        """The ONE way to append: an exclusive lock over load -> verify ->
        allocate sequence/head -> append, so two concurrent operator commands
        can never both take sequence N (reviewer 2026-09-12). Yields a fresh,
        verified ledger; ``append_locked`` writes under the same lock."""
        directory = Path(launch_dir) / LEDGER_DIR
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / LOCK_NAME).open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # Under the writer lock a torn tail is OURS to repair (an earlier
            # append died mid-write): re-read and truncate here, never in load().
            path = directory / LEDGER_NAME
            if path.exists():
                cls._read_lines(path, repair=True)
            ledger = cls.load(launch_dir, plan, secret)
            ledger._locked_dir = launch_dir
            ledger._secret = secret
            try:
                yield ledger
            finally:
                ledger._locked_dir = None
                fcntl.flock(lock, fcntl.LOCK_UN)

    def append_locked(self, entry: dict) -> dict:
        """Append under ``transaction``: the entry must continue THIS ledger
        (sequence == next, previous hash == head) and re-verify with it."""
        launch_dir = getattr(self, "_locked_dir", None)
        if launch_dir is None:
            raise AmendmentError("append_locked requires Ledger.transaction")
        if entry.get("sequence") != self.next_sequence or entry.get("previous_entry_sha256") != self.head_hash:
            raise AmendmentError("amendment entry does not continue the current ledger head (concurrent append?)")
        secret = getattr(self, "_secret", None)
        Ledger.verify_entries(self.plan, self.entries + [entry], trust_secret() if secret is None else secret)
        path = Path(launch_dir) / LEDGER_DIR / LEDGER_NAME
        with path.open("ab") as fh:
            fh.write((json.dumps(entry, sort_keys=True) + "\n").encode())
            fh.flush()
            os.fsync(fh.fileno())
        self.entries.append(entry)
        return entry

    @classmethod
    def from_document(cls, document, plan, secret: bytes | None = None) -> "Ledger":
        """The delivered snapshot (``amendments.json``): its ``sequence`` must
        equal its contents (entry count and last entry sequence)."""
        from mesh.runtime.start_line import digest
        if not isinstance(document, dict) or document.get("schema") != DOCUMENT_SCHEMA:
            raise AmendmentError("amendments document schema mismatch")
        if document.get("plan_sha256") != digest(plan):
            raise AmendmentError("amendments document belongs to another launch plan")
        entries = document.get("entries")
        if not isinstance(entries, list):
            raise AmendmentError("amendments document entries must be a list")
        declared = document.get("sequence")
        if declared != len(entries) or (entries and entries[-1].get("sequence") != declared):
            raise AmendmentError("amendments document sequence does not match its entries")
        return cls.verify_entries(plan, entries, trust_secret() if secret is None else secret)

    @classmethod
    def load_delivered(cls, directory, plan, secret: bytes | None = None) -> "Ledger | None":
        """A host's delivered document; None when none was delivered. Any
        defect raises: a broken ledger authorizes nothing and is loud.
        REPLAY PROTECTION (reviewer 2026-09-12): the host records the highest
        ledger head it has ever verified (``amendments.head.json``, durable);
        a document behind that head is refused (signatures prove
        authenticity, not freshness), a document at the same sequence with a
        different digest is a fork and refuses too."""
        from mesh.runtime.start_line import atomic_json
        directory = Path(directory)
        path = directory / DOCUMENT_NAME
        if not path.exists():
            return None
        if path.is_symlink() or path.stat().st_size > (4 << 20):
            raise AmendmentError("unsafe amendments document")
        head_path = directory / HEAD_NAME
        # Document read, verify, head compare and head persist are ONE
        # exclusive section across every rank/process of the host (reviewer
        # 2026-09-12: two concurrent readers could move the recorded head
        # backwards). Reading the document inside the lock means a reader
        # delayed behind a newer delivery sees the newer document, not a
        # stale parse of the old one.
        with (directory / HEAD_LOCK_NAME).open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ledger = cls.from_document(json.loads(path.read_text()), plan, secret)
            sequence, fingerprint = ledger.next_sequence - 1, ledger.digest()
            seen = None
            if head_path.exists():
                try:
                    seen = json.loads(head_path.read_text())
                except (OSError, ValueError) as exc:
                    raise AmendmentError("unreadable amendments head record") from exc
            if seen is not None:
                if int(seen.get("sequence", -1)) > sequence:
                    raise AmendmentError(f"stale amendments document (sequence {sequence} behind the observed head {seen['sequence']}: replay refused)")
                if int(seen.get("sequence", -1)) == sequence and seen.get("digest") != fingerprint:
                    raise AmendmentError("amendments document forks the observed head at the same sequence")
            if seen is None or int(seen.get("sequence", -1)) < sequence:
                atomic_json(head_path, {"sequence": sequence, "digest": fingerprint, "plan_sha256": document_plan(ledger)})
        return ledger

    # -- persistence ------------------------------------------------------
    def append(self, launch_dir, entry: dict) -> dict:
        """Append ONE signed entry (takes the ledger transaction lock)."""
        with Ledger.transaction(launch_dir, self.plan, getattr(self, "_secret", None)) as fresh:
            fresh.append_locked(entry)
            self.entries = list(fresh.entries)
        return entry

    def document(self) -> dict:
        from mesh.runtime.start_line import digest
        return {"schema": DOCUMENT_SCHEMA, "plan_sha256": digest(self.plan), "launch_id": self.plan["launch_id"],
                "sequence": self.next_sequence - 1, "entries": list(self.entries)}

    def digest(self) -> str:
        return _sha(self.document())

    # -- queries ----------------------------------------------------------
    @property
    def next_sequence(self) -> int:
        return len(self.entries) + 1

    @property
    def head_hash(self) -> str:
        """The value the NEXT entry must bind as ``previous_entry_sha256``."""
        from mesh.runtime.start_line import digest
        return entry_sha256(self.entries[-1]) if self.entries else digest(self.plan)

    def revoked_sequences(self) -> set[int]:
        return {int(e["revokes"]) for e in self.entries if e.get("kind") == "revocation"}

    def active_amendments(self) -> list[dict]:
        revoked = self.revoked_sequences()
        return [e for e in self.entries if e.get("kind") == "amendment" and e.get("active") and e["sequence"] not in revoked]

    def amendments_for(self, node, role) -> list[dict]:
        node = int(node)
        return [e for e in self.active_amendments()
                if node in e["authorized"]["nodes"] and str(role) in e["authorized"]["roles"]]

    def authorized_hashes(self, node, role) -> set[str]:
        """Every source hash ``node`` may run in ``role``: the plan's own plus
        each active amendment that names it."""
        return {self.plan["source_sha256"]} | {e["source_sha256"] for e in self.amendments_for(node, role)}

    def authorizes(self, node, role, source_sha256) -> bool:
        return self.verified and source_sha256 in self.authorized_hashes(node, role)

    def entry_for_hash(self, source_sha256) -> dict | None:
        for e in self.entries:
            if e.get("kind") == "amendment" and e.get("source_sha256") == source_sha256:
                return e
        return None


def document_plan(ledger: Ledger) -> str:
    from mesh.runtime.start_line import digest
    return digest(ledger.plan)


def authorized_source(plan, ledger: Ledger | None, node, role, source_sha256) -> bool:
    """True when ``source_sha256`` may run on ``node`` as ``role``: the plan's
    sealed hash always; otherwise only through a verified, active amendment."""
    if source_sha256 == plan["source_sha256"]:
        return True
    return ledger is not None and ledger.authorizes(node, role, source_sha256)


def classify_touched(touched_files) -> str:
    """``fleet-protocol`` when any touched path is a protocol/persisted-state
    module (PROTOCOL_PREFIXES), else ``box-local``. Review aid only."""
    for name in touched_files:
        name = str(name)
        if any(name == p or name.startswith(p) for p in PROTOCOL_PREFIXES):
            return "fleet-protocol"
    return "box-local"


def touched_between(parent_manifest: dict, child_manifest: dict) -> list[str]:
    """Files whose content differs between two frozen source manifests
    (``{'files': {path: sha}}``), added and removed included."""
    a = dict(parent_manifest.get("files", {}))
    b = dict(child_manifest.get("files", {}))
    return sorted({p for p in set(a) | set(b) if a.get(p) != b.get(p)})
