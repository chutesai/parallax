"""Validator re-issue of the run's signed bootstrap source document.

The run root signs the bootstrap source document once, at the ceremony, with a lifetime. The root
key is not on any relay or validator host, so nothing on those hosts can renew the document; a
relay restarted after the lifetime refused its sidecar and exited.

Rule (selected only by a sealed ``relay_tier_policy`` together with a sealed validator quorum):

* A validator, holding its own single key, re-issues: it copies the root-signed source list and
  run id unchanged into a new ``bootstrap-source`` body with a fresh time, expiry and a higher
  sequence, and signs it with its own key. It never changes the list.
* A relay whose root document has expired accepts a re-issue only when at least the sealed
  threshold of DISTINCT sealed validators have each signed a document that
  ``bootstrap.validate_source_doc`` accepts with that validator's key as the signer (same schema,
  lifetime, clock skew, run and sequence checks as for the root; an expired one is refused), and
  whose source list and run id equal the root-signed original's. The original's root signature is
  still checked; only its lifetime is carried by the validators.
* The root-signed document is never accepted after its own lifetime, and it is never handed to
  the native child after that. The child is started from the peer records of the signed head for
  the peers the re-issue names.

Nothing here runs unless the sealed blocks are present.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from mesh.discovery import bootstrap as B
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

log = logging.getLogger(__name__)

# Directory, next to the run's bootstrap-source.cbor, holding one file per validator.
REISSUE_DIR = "bootstrap-source-reissue"
# A re-issue lives one hour and each validator signs a new one every ten minutes.
REISSUE_LIFETIME_MS = 3_600_000
REISSUE_INTERVAL_S = 600.0
_MAX_FILES = 64
# The waiting relay repeats its alarm line at most this often (every refused start is still
# reported to the relay's own retry log and alarm state).
_ALARM_EVERY_S = 30.0
_last_alarm = float("-inf")
_CAP = 64 * 1024


def gate(run_object: Mapping | None) -> bool:
    """True only when the sealed relay tier policy and a sealed validator set are present."""
    if not isinstance(run_object, Mapping) or not isinstance(run_object.get("relay_tier_policy"), Mapping):
        return False
    return run_object.get("validator_quorum") is not None or run_object.get("open_admission") is not None


def sealed_validators(run_object: Mapping) -> tuple[int, dict[str, bytes]]:
    """``(threshold, {validator_id: pubkey})`` from the sealed run object."""
    from mesh.control.ownership_epoch import extract_validator_quorum

    quorum = run_object.get("validator_quorum")
    if isinstance(quorum, Mapping):
        fixed = dict(quorum)
        fixed["validators"] = [
            dict(row, pubkey=bytes.fromhex(row["pubkey"]) if isinstance(row.get("pubkey"), str) else row.get("pubkey"))
            for row in quorum.get("validators", ())
        ]
        run_object = dict(run_object, validator_quorum=fixed)
    return extract_validator_quorum(run_object)


def _original(raw: bytes, root: bytes, run_id: str) -> dict:
    """The root-signed document's body. Signature, schema and run are checked; lifetime is not."""
    try:
        verified = envelope.verify(B.SOURCE_RECORD, bytes(raw), bytes(root),
                                   max_size=envelope.envelope_limit(B.SOURCE_RECORD))
    except ValueError as exc:
        raise DynError(D.RECORD_REJECTED, "B1.4") from exc
    if verified.signer_pubkey != bytes(root):
        raise DynError(D.CERT_INVALID, "image root")
    body = verified.body
    B._schema_doc(body)
    B._parse_sources(body.get("sources"))
    if body.get("run_id") != run_id:
        raise DynError(D.WRONG_RUN, "run_id")
    return body


def expired_only(raw: bytes, root: bytes, now: int, run_id: str) -> bool:
    """True when the root-signed document is authentic and well formed and only its lifetime ended."""
    try:
        body = _original(raw, root, run_id)
    except (DynError, ValueError):
        return False
    try:
        time_ms = B._uint(body, "time_unix_ms")
        expiry = B._uint(body, "expiry_unix_ms")
    except DynError:
        return False
    if expiry < time_ms or expiry - time_ms > B.DOC_LIFETIME_MS or time_ms > now + B.MAX_SKEW_MS:
        return False
    return B._expired(expiry, now)


@dataclass(frozen=True)
class Report:
    threshold: int
    valid: dict  # validator_id -> VerifiedSourceDoc (freshest per signer)
    refused: tuple  # reasons, one per refused candidate


@dataclass(frozen=True)
class Accepted:
    signers: dict  # validator_id -> VerifiedSourceDoc
    sources: tuple
    expiry_unix_ms: int
    floors: dict  # pubkey -> (seq, envelope) to persist


def read_candidates(directory: Path) -> list[bytes]:
    """Regular files in the re-issue directory. Symlinks, oversize files and extra files are skipped."""
    directory = Path(directory)
    out: list[bytes] = []
    try:
        names = sorted(p for p in directory.iterdir() if p.name.endswith(".cbor"))
    except OSError:
        return out
    for path in names[:_MAX_FILES]:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            continue
        with os.fdopen(fd, "rb") as stream:
            raw = stream.read(_CAP + 1)
        if 0 < len(raw) <= _CAP:
            out.append(raw)
    return out


def examine(original_raw: bytes, root: bytes, run_object: Mapping, candidates, *,
            now: int, run_id: str, floors: Mapping[bytes, tuple[int, bytes]]) -> Report:
    """Check every candidate. Raises only when the original itself is not the root's document."""
    original = _original(original_raw, root, run_id)
    want_sources = cbor.encode(original["sources"])
    threshold, validators = sealed_validators(run_object)
    by_kid = {ids.kid(pub): (vid, pub) for vid, pub in validators.items()}
    valid: dict = {}
    refused: list[str] = []
    for raw in candidates:
        try:
            opened = envelope.open_envelope(bytes(raw), max_size=_CAP)
            signer = by_kid.get(bytes(opened.get("signer_key_id", b"")))
            if signer is None:
                raise DynError(D.CERT_INVALID, "not a sealed validator")
            vid, pub = signer
            doc = B.validate_source_doc(bytes(raw), B.DocCheck(pub, now, floors.get(pub), run_id))
            body = envelope.open_envelope(doc.envelope)["_body"]
            if cbor.encode(body["sources"]) != want_sources:
                raise DynError(D.CERT_INVALID, "sources differ from the root-signed document")
            if any(row.role != "relay" for row in doc.sources):
                raise DynError(D.ROLE_DENIED, "D8_DISABLED")
        except (DynError, ValueError, KeyError, TypeError) as exc:
            refused.append(str(exc))
            continue
        held = valid.get(vid)
        if held is None or doc.seq > held.seq:
            valid[vid] = doc
    return Report(threshold, valid, tuple(refused))


def accept(original_raw: bytes, root: bytes, run_object: Mapping, candidates, *,
           now: int, run_id: str, floors: Mapping[bytes, tuple[int, bytes]]) -> Accepted:
    """A fresh quorum of validator re-issues, or RETRY_UNAVAILABLE. Nothing weaker is accepted."""
    report = examine(original_raw, root, run_object, candidates, now=now, run_id=run_id, floors=floors)
    if len(report.valid) < report.threshold:
        raise DynError(
            D.RETRY_UNAVAILABLE,
            "bootstrap source expired; fresh validator re-issues "
            f"{len(report.valid)}/{report.threshold} (refused {len(report.refused)})",
        )
    _threshold, validators = sealed_validators(run_object)
    best = sorted(report.valid.items(), key=lambda item: (-item[1].expiry_unix_ms, item[0]))[:report.threshold]
    any_doc = best[0][1]
    return Accepted(
        signers=dict(report.valid),
        sources=any_doc.sources,
        expiry_unix_ms=min(doc.expiry_unix_ms for _vid, doc in best),
        floors={validators[vid]: (doc.seq, doc.envelope) for vid, doc in report.valid.items()},
    )


def issue(original_raw: bytes, root: bytes, run_object: Mapping, *, validator_id: str, seed: bytes,
          now: int, run_id: str, previous: bytes | None = None,
          lifetime_ms: int = REISSUE_LIFETIME_MS) -> bytes:
    """One validator signs a fresh copy of the root's source list with its own sealed key."""
    if not gate(run_object):
        raise DynError(D.REFUSED_POLICY, "relay_tier_policy with a validator quorum is not sealed")
    _threshold, validators = sealed_validators(run_object)
    pub = envelope.pubkey_of_seed(bytes(seed))
    if validators.get(str(validator_id)) != pub:
        raise DynError(D.REFUSED_POLICY, "this key is not the sealed validator " + str(validator_id))
    if isinstance(lifetime_ms, bool) or not isinstance(lifetime_ms, int) or not 0 < lifetime_ms <= B.DOC_LIFETIME_MS:
        raise DynError(D.CERT_INVALID, "lifetime")
    original = _original(original_raw, root, run_id)
    seq = int(original["seq"])
    if previous is not None:
        try:
            old = envelope.verify(B.SOURCE_RECORD, bytes(previous), pub)
            seq = max(seq, int(old.body["seq"]))
        except (DynError, ValueError, KeyError, TypeError):
            pass
    body = {
        "v": 1,
        "seq": seq + 1,
        "time_unix_ms": int(now),
        "expiry_unix_ms": int(now) + int(lifetime_ms),
        "run_id": original["run_id"],
        "sources": original["sources"],
    }
    raw = B.sign_source_doc(body, bytes(seed))
    B.validate_source_doc(raw, B.DocCheck(pub, int(now), None, run_id))
    return raw


def _atomic(path: Path, raw: bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def load_run(run_dir: Path, run_object_path: Path | None = None):
    """Root key, sealed run object body and run id from a run directory (signatures checked)."""
    from mesh.control import schema as S

    run_dir = Path(run_dir)
    root = (run_dir / "root.pub").read_bytes()
    control = envelope.verify("control-service-cert", (run_dir / "control-service-cert.cbor").read_bytes(), root)
    path = Path(run_object_path) if run_object_path is not None else run_dir / "run-object.cbor"
    run_object = envelope.verify("run-object", path.read_bytes(), control.body["subject_pubkey"]).body
    return root, run_object, S.binding_of(run_object)["run_id"]


def issue_once(*, validator_id: str, seed_file: Path, run_dir: Path, out_dir: Path | None = None,
               run_object_path: Path | None = None, lifetime_ms: int = REISSUE_LIFETIME_MS,
               now_ms: int | None = None) -> Path:
    """Sign one re-issue and publish it as ``<out_dir>/<validator_id>.cbor``."""
    run_dir = Path(run_dir)
    out_dir = run_dir / REISSUE_DIR if out_dir is None else Path(out_dir)
    root, run_object, run_id = load_run(run_dir, run_object_path)
    seed = Path(seed_file).read_bytes()
    if "/" in str(validator_id) or not str(validator_id):
        raise DynError(D.REFUSED_POLICY, "validator id")
    # The validator's own last document (kept beside its key) carries its sequence.
    own = Path(seed_file).parent / f"{validator_id}.{REISSUE_DIR}.cbor"
    previous = None
    for candidate in (own, out_dir / f"{validator_id}.cbor"):
        if candidate.is_file() and not candidate.is_symlink():
            data = candidate.read_bytes()
            try:
                seq = int(envelope.verify(B.SOURCE_RECORD, data, envelope.pubkey_of_seed(seed)).body["seq"])
            except (DynError, ValueError, KeyError, TypeError):
                continue
            if previous is None or seq > previous[0]:
                previous = (seq, data)
    now = time.time_ns() // 1_000_000 if now_ms is None else int(now_ms)
    raw = issue((run_dir / "bootstrap-source.cbor").read_bytes(), root, run_object,
                validator_id=str(validator_id), seed=seed, now=now, run_id=run_id,
                previous=None if previous is None else previous[1], lifetime_ms=lifetime_ms)
    _atomic(own, raw, 0o600)
    target = out_dir / f"{validator_id}.cbor"
    _atomic(target, raw)
    return target


def issue_loop(stop, *, interval_s: float = REISSUE_INTERVAL_S, **kwargs) -> None:
    """Re-issue now and then every ``interval_s`` until ``stop`` is set. A failure is logged and retried."""
    while not stop.is_set():
        try:
            target = issue_once(**kwargs)
            log.info("BOOTSTRAP_SOURCE_REISSUED validator=%s file=%s", kwargs.get("validator_id"), target)
            wait = float(interval_s)
        except Exception as exc:  # noqa: BLE001 - the loop must outlive any one failure
            log.error("BOOTSTRAP_SOURCE_REISSUE_FAILED validator=%s error=%s", kwargs.get("validator_id"), exc)
            wait = min(float(interval_s), 30.0)
        stop.wait(wait)


# ---------------------------------------------------------------------------
# Relay side
# ---------------------------------------------------------------------------

def _floor_dir(state: Path) -> Path:
    return Path(state) / "bootstrap-reissue-floor"


def _read_floors(state: Path, validators: Mapping[str, bytes]) -> dict[bytes, tuple[int, bytes]]:
    floors: dict[bytes, tuple[int, bytes]] = {}
    for vid, pub in validators.items():
        path = _floor_dir(state) / f"{vid}.cbor"
        if not path.is_file() or path.is_symlink():
            continue
        raw = path.read_bytes()
        try:
            floors[pub] = (int(envelope.verify(B.SOURCE_RECORD, raw, pub).body["seq"]), raw)
        except (DynError, ValueError, KeyError, TypeError):
            raise DynError(D.REFUSED_STATE, "bootstrap re-issue floor") from None
    return floors


def relay_inputs(*, run_dir: Path, state: Path, root: bytes, run_object: Mapping, original_raw: bytes,
                 now: int, run_id: str, peer_records: Mapping[bytes, bytes], own_peer: bytes) -> Path | None:
    """Relay start with an expired root document: a fresh validator quorum or RETRY_UNAVAILABLE.

    Returns the certified cache file for the child (or None when no named peer has a live record).
    """
    state = Path(state)
    threshold, validators = sealed_validators(run_object)
    floors = _read_floors(state, validators)
    candidates = read_candidates(Path(run_dir) / REISSUE_DIR)
    try:
        accepted = accept(original_raw, root, run_object, candidates, now=now, run_id=run_id, floors=floors)
    except DynError as exc:
        global _last_alarm
        if exc.status == D.RETRY_UNAVAILABLE and time.monotonic() - _last_alarm >= _ALARM_EVERY_S:
            _last_alarm = time.monotonic()
            log.error(
                "BOOTSTRAP_SOURCE_REISSUE_ALARM the root-signed bootstrap source has expired and no fresh "
                "quorum of validator re-issues is in %s (need %d of %d validators): %s; the sidecar is not "
                "started; still trying", Path(run_dir) / REISSUE_DIR, threshold, len(validators), exc)
        raise
    for pub, (seq, raw) in accepted.floors.items():
        vid = next(v for v, p in validators.items() if p == pub)
        held = floors.get(pub)
        if held is None or held[0] < seq:
            _atomic(_floor_dir(state) / f"{vid}.cbor", raw, 0o600)
    log.warning("BOOTSTRAP_SOURCE_REISSUE_ACCEPTED signers=%s expiry_unix_ms=%d",
                sorted(accepted.signers), accepted.expiry_unix_ms)
    named = {bytes(s.peer_id): s for s in accepted.sources}
    cache = B.PeerCache()
    rows = []
    for peer, raw in sorted(peer_records.items()):
        source = named.get(bytes(peer))
        if source is None or bytes(peer) == bytes(own_peer):
            continue
        try:
            cache.admit(bytes(peer), bytes(raw), now, operator_id=source.operator_id, expected_role="relay")
        except DynError:
            continue
        rows.append({"envelope_hex": bytes(raw).hex(), "operator_id": source.operator_id,
                     "peer_id_hex": bytes(peer).hex(), "role": "relay"})
    if not rows:
        return None
    path = state / "bootstrap-reissue-cache.json"
    _atomic(path, json.dumps(rows, separators=(",", ":"), sort_keys=True).encode(), 0o600)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mesh.discovery.source_reissue",
        description="One validator re-issues the run's bootstrap source document with its own key.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("issue")
    p.add_argument("--validator-id", required=True)
    p.add_argument("--seed-file", type=Path, required=True, help="this validator's 32-byte seed; the only key read")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--run-object", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--lifetime-ms", type=int, default=REISSUE_LIFETIME_MS)
    p.add_argument("--interval-s", type=float, default=REISSUE_INTERVAL_S)
    p.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    kwargs = dict(validator_id=args.validator_id, seed_file=args.seed_file, run_dir=args.run_dir,
                  out_dir=args.out_dir, run_object_path=args.run_object, lifetime_ms=args.lifetime_ms)
    if args.once:
        try:
            target = issue_once(**kwargs)
        except (DynError, OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps({"reissued": str(target)}), flush=True)
        return 0
    import threading

    logging.basicConfig(level=logging.INFO)
    issue_loop(threading.Event(), interval_s=args.interval_s, **kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
