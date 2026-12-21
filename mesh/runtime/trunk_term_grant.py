"""Lease terms of trunk fragments granted outside the relay: validator-signed term grants.

Selected only by the sealed ``legacy_trunk_home.signed_terms`` (absent: nothing here runs).

Why. A relay is trusted to be available, not to say who holds a fragment. While the relay that
grants a home's lease also mints the term, one compromised relay can hand the same term to two
homes; both then sign honestly at a term every learner accepts, and the fleet splits. A term row
the relay itself writes to the control store does not change that (the relay can skip the write,
or rewrite the row: it holds store credentials).

What a term is here. A GRANT: the statement ``(run, fragment, term, holder_id, home_pubkey)``
signed by a quorum of the run's sealed validators. Each validator signs with its own key in its
own process (``TermSigner``) and only

- for a claim signed by the home key the run seals for that holder
  (``legacy_trunk_home.home_pubkeys``): a relay holds no such key and can claim nothing;
- for a term above every term it has signed for that fragment (its own durable record, written
  before the signature leaves the process) and above the term of the grant in the control store;
- for one home per (fragment, term): the home it signed a term over to may ask again, any other
  home is refused that term for good.

Two different homes can therefore never both hold a quorum for one (fragment, term) while the
sealed threshold is a majority of the sealed validators (two quorums share a validator, and that
validator signed one of them). ``verify_grant`` refuses a run whose threshold is not a majority.

The control store orders publication: the home writes its grant with a compare-and-swap on the
fragment's row (``/<run_id>/trunk/term_grant/<fragment>``), and a copy under the term log
(``.../term_grant_log/<fragment>/<term>``) in the same transaction. The row is NOT what makes a
term true: the signatures are. Anyone with store credentials can delete or roll back the row; a
reader holds the highest term it verified and never goes back (``GrantBook``), and a validator's
floor is its own record, so a rolled-back row cannot make a term come back.

Who does what (the hooks into the lane's existing code are listed in the status file):

- home: ``claim`` with its own store client and its own key, after the relay answered its lease
  call; the term it signs records at is the grant's term, never the relay's answer;
- relay and learner: ``GrantBook.allows(fragment, term, home_pubkey)`` before a record signed at
  ``term`` by ``home_pubkey`` is believed; ``GrantBook.term(fragment)`` is the verified term, so
  an unsigned head term from a relay is not needed even as a hint.

Each grant names the grant it follows (``prev_term``, ``prev_sha256``: the digest of that grant's
payload; zero for a fragment's first). A validator signs a claim only when it can verify the grant
named (the claimant shows it, or the control store's term log holds it). This does not stop a
validator that signs one term over to two homes (with two of three, the two quorums share only
that validator); it makes the result DETECTABLE by whoever sees enough of it: two verified grants
of one (fragment, term) to different homes, or a verified grant whose predecessor is not the grant
one holds for that term. Whoever detects it (a validator, a home at publication, a relay's or
learner's ``GrantBook``) raises the alarm ``TRUNK_TERM_SPLIT``, stops serving that fragment from
that term on, and writes the two grants to ``/<run_id>/trunk/term_split/<fragment>`` when it has a
store client: evidence that proves itself (``verify_split``) and that everybody else reads.

No expiry lives in the grant. Whether a holder is alive stays the relay's lease (an availability
question); a takeover by another home is a claim at a higher term, which deposes the earlier
holder by the term rule the record signatures already enforce.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from mesh.wire.status import DynError, DynStatus

SEALED_KEY = "signed_terms"
GRANT_KEY = "/{run_id}/trunk/term_grant/{fragment}"
GRANT_LOG_KEY = "/{run_id}/trunk/term_grant_log/{fragment}/{term:020d}"
SIGNER_ADDR_KEY = "/{run_id}/trunk/term_signer/{validator_id}"
DOMAIN_SIGNER_ADDR = b"mesh-trunk-term-signer-address-v1\0"
DOMAIN_FLOORS = b"mesh-trunk-term-floors-v1\0"
RECOVER_RETRY_S = 3.0
MAX_SIGNER_URL = 256
DOMAIN_GRANT = b"mesh-trunk-term-grant-v1"
DOMAIN_CLAIM = b"mesh-trunk-term-claim-v1\0"
MAX_GRANT_BYTES = 8192
MAX_CLAIM_BYTES = 1024
MAX_TERM = (1 << 53) - 1
CLAIM_SKEW_MS = 300_000
HISTORY_PER_FRAGMENT = 16          # earlier terms a reader keeps the holder of (records of deposed terms)
MAX_FRAGMENTS = 4096
DOMAIN_TERM_NOW = b"mesh-trunk-term-now-v1\0"       # a validator's signed answer to "which term do you know of"
DOMAIN_TERM_ASK = b"mesh-trunk-term-ask-v1\0"       # the asker's signed question (a sealed home or validator key)
# A validator signs a term at most this far above everything it knows of for the fragment (its own
# record, the store's verified grant, its floors). Honest claims are "the next term"; a term far above
# is a mistake or an attempt to use the term space up (2**53 terms: 2**33 steps of this size).
MAX_TERM_STEP = 1 << 20

SPLIT_KEY = "/{run_id}/trunk/term_split/{fragment}"
NO_PREV = bytes(32)

_PAYLOAD_KEYS = frozenset({"v", "run_id", "run_genesis_id", "lineage_id", "fragment", "term", "holder_id",
                           "home_pubkey", "issued_at_ms", "prev_term", "prev_sha256"})


class TermSplit(DynError):
    """Two validator-signed grants of one (fragment, term) to different homes exist (or one is
    proven by a later grant that follows it). Nothing is served for the fragment from that term on."""

    def __init__(self, fragment: int, term: int, detail: str = "") -> None:
        super().__init__(DynStatus.REFUSED_BINDING,
                         f"TRUNK_TERM_SPLIT fragment {int(fragment)} term {int(term)}: {detail}"[:300])
        self.fragment, self.term = int(fragment), int(term)


def _alarm_split(fragment: int, term: int, detail: str) -> None:
    import logging

    logging.getLogger("mesh.trunk.term").critical(
        "TRUNK_TERM_SPLIT fragment=%d term=%d: %s. The fragment is stopped here from that term on; "
        "an operator decides how it resumes.", int(fragment), int(term), detail)


def payload_digest(payload: Mapping[str, Any]) -> bytes:
    """What a later grant names as its predecessor: the digest of a grant's payload."""
    from mesh.wire import cbor

    return hashlib.sha256(DOMAIN_GRANT + cbor.encode(dict(payload))).digest()


class TermRefused(DynError):
    """A validator's refusal; ``floor`` is the lowest term it would not refuse as stale (0: unknown)."""

    def __init__(self, msg: str, *, floor: int = 0) -> None:
        super().__init__(DynStatus.REFUSED_BINDING, msg)
        self.floor = int(floor)


def _reject(msg: str) -> DynError:
    return DynError(DynStatus.RECORD_REJECTED, msg)


def validate_sealed(cfg: Mapping[str, Any]) -> None:
    """Shape of the sealed key inside ``legacy_trunk_home`` (called where that block is validated)."""
    if cfg.get(SEALED_KEY) is not True:
        raise _reject("legacy_trunk_home.signed_terms must be true when present")
    if not isinstance(cfg.get("home_pubkeys"), Mapping) or not cfg["home_pubkeys"]:
        raise _reject("legacy_trunk_home.signed_terms needs legacy_trunk_home.home_pubkeys (a grant names a sealed home key)")


def enabled(run_object: Mapping[str, Any] | None) -> bool:
    lth = run_object.get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    return isinstance(lth, Mapping) and lth.get(SEALED_KEY) is True


def _sealed_home_key(run_object: Mapping[str, Any], holder_id: int) -> bytes | None:
    lth = run_object.get("legacy_trunk_home")
    keys = lth.get("home_pubkeys") if isinstance(lth, Mapping) else None
    raw = keys.get(str(int(holder_id))) if isinstance(keys, Mapping) else None
    if isinstance(raw, (bytes, bytearray)) and len(raw) == 32:
        return bytes(raw)
    if isinstance(raw, str) and len(raw) == 64:
        try:
            return bytes.fromhex(raw)
        except ValueError:
            return None
    return None


def _validators(run_object: Mapping[str, Any]) -> tuple[dict[str, bytes], int]:
    from mesh.control import open_admission as OA

    vmap, threshold, _policy = OA.validator_map(dict(run_object))
    if 2 * int(threshold) <= len(vmap):
        # two disjoint quorums could each sign another holder for one term
        raise DynError(DynStatus.REFUSED_POLICY,
                       f"signed terms need a majority quorum: threshold {threshold} of {len(vmap)} validators is not one")
    return vmap, int(threshold)


def quorum_known_term(values: Sequence[int], threshold: int) -> int:
    """The highest term that at least ``threshold`` of the answers put at or above: what a quorum of
    validators backs, whatever one of them says. One validator answering 2**53-1 moves nothing; a
    term a quorum signed is known to a quorum."""
    ordered = sorted((int(v) for v in values), reverse=True)
    return ordered[int(threshold) - 1] if len(ordered) >= int(threshold) >= 1 else 0


def quorum_next_term(lowest_ok: Sequence[int], threshold: int) -> int:
    """From what each answering validator says is the lowest term it would sign (the term itself for
    one that signed, the floor a refusal names): the lowest term a quorum of them would sign, 0 when
    fewer than a quorum said anything. The ``threshold``-th LOWEST: a validator naming 2**53-1 is
    outvoted by the others, and where it is not (too few others answer) the term it names is one
    the honest validators refuse as too far."""
    ordered = sorted(int(v) for v in lowest_ok if int(v) > 0)
    return ordered[int(threshold) - 1] if len(ordered) >= int(threshold) >= 1 else 0


def quorum_affirms(values: Sequence[int], threshold: int, term: int) -> bool:
    """True when at least ``threshold`` validators answered a term at or below ``term``: a quorum
    says, each for what it signed and holds, that nothing is above ``term``. Any later grant was signed
    by a quorum, so fewer than ``threshold`` validators can still answer at or below an earlier term:
    this is as strict as "no answer above" is for validators that crash, and one validator that lies
    upwards cannot stop a home whose term a quorum affirms."""
    return sum(1 for v in values if int(v) <= int(term)) >= int(threshold)


def check_payload(run_object: Mapping[str, Any], payload: Any) -> dict[str, Any]:
    """A grant payload against the sealed run: binding, shape, and the holder's SEALED home key."""
    if type(payload) is not dict or set(payload) != _PAYLOAD_KEYS or payload.get("v") != 1:
        raise _reject("malformed term grant payload")
    for key in ("run_id", "run_genesis_id", "lineage_id"):
        if type(payload[key]) is not str or payload[key] != str(run_object.get(key, "")):
            raise DynError(DynStatus.REFUSED_BINDING, f"term grant {key} is not this run's")
    for key, low, high in (("fragment", 0, MAX_FRAGMENTS - 1), ("term", 1, MAX_TERM), ("holder_id", 0, MAX_TERM),
                           ("issued_at_ms", 0, 1 << 62)):
        if type(payload[key]) is not int or not low <= payload[key] <= high:
            raise _reject(f"term grant {key} out of range")
    lth = run_object.get("legacy_trunk_home")
    n_fragments = int(lth.get("n_fragments", 24)) if isinstance(lth, Mapping) else 24
    if payload["fragment"] >= n_fragments:
        raise _reject("term grant names a fragment this run does not have")
    pub = payload["home_pubkey"]
    if type(pub) is not bytes or len(pub) != 32:
        raise _reject("term grant home_pubkey must be 32 bytes")
    prev_term, prev_sha = payload["prev_term"], payload["prev_sha256"]
    if (type(prev_term) is not int or not 0 <= prev_term < payload["term"] or type(prev_sha) is not bytes
            or len(prev_sha) != 32 or (prev_term == 0) != (prev_sha == NO_PREV)):
        raise _reject("term grant does not name the grant it follows (prev_term below its term, a 32 byte digest)")
    sealed = _sealed_home_key(run_object, payload["holder_id"])
    if sealed is None or sealed != pub:
        raise DynError(DynStatus.REFUSED_BINDING, "term grant names a home key the run does not seal for that holder")
    return payload


def build_payload(run_object: Mapping[str, Any], *, fragment: int, term: int, holder_id: int, home_pubkey: bytes,
                  issued_at_ms: int | None = None, prev: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``prev``: the verified grant this one follows (``verify_grant``'s result), None for a fragment's first."""
    return {
        "v": 1, "run_id": str(run_object["run_id"]), "run_genesis_id": str(run_object["run_genesis_id"]),
        "lineage_id": str(run_object["lineage_id"]), "fragment": int(fragment), "term": int(term),
        "holder_id": int(holder_id), "home_pubkey": bytes(home_pubkey),
        "issued_at_ms": int(time.time_ns() // 1_000_000) if issued_at_ms is None else int(issued_at_ms),
        "prev_term": int(prev["term"]) if prev else 0,
        "prev_sha256": bytes(prev["payload_sha256"]) if prev else NO_PREV,
    }


def sign_claim(home_seed: bytes, payload_cbor: bytes) -> bytes:
    from mesh.control import open_admission as OA

    return OA.sign_bytes(bytes(home_seed), DOMAIN_CLAIM + bytes(payload_cbor))


def verify_grant(raw: bytes, run_object: Mapping[str, Any], *, fragment: int | None = None,
                 min_term: int = 0) -> dict[str, Any]:
    """A quorum-signed grant, fail closed. Returns ``{fragment, term, holder_id, home_pubkey, signers}``."""
    from mesh.control import open_admission as OA
    from mesh.wire import cbor

    if not isinstance(raw, (bytes, bytearray)) or not 0 < len(raw) <= MAX_GRANT_BYTES:
        raise _reject("term grant size invalid")
    _validators(run_object)
    try:
        doc = cbor.decode(bytes(raw), max_size=MAX_GRANT_BYTES)
    except Exception as exc:  # noqa: BLE001 - one reason
        raise _reject(f"term grant is not signed CBOR: {type(exc).__name__}") from None
    payload, signers = OA.verify_validator_quorum(dict(run_object), DOMAIN_GRANT, doc)
    payload = check_payload(run_object, payload)
    if fragment is not None and payload["fragment"] != int(fragment):
        raise DynError(DynStatus.REFUSED_BINDING, "term grant is for another fragment")
    if payload["term"] < int(min_term):
        raise DynError(DynStatus.REFUSED_BINDING, f"term grant {payload['term']} is below the term already held {int(min_term)}")
    return {"fragment": payload["fragment"], "term": payload["term"], "holder_id": payload["holder_id"],
            "home_pubkey": payload["home_pubkey"], "signers": tuple(signers), "issued_at_ms": payload["issued_at_ms"],
            "prev_term": payload["prev_term"], "prev_sha256": payload["prev_sha256"],
            "payload_sha256": payload_digest(payload)}


def split_evidence(a_raw: bytes, b_raw: bytes) -> bytes:
    from mesh.wire import cbor

    first, second = sorted((bytes(a_raw), bytes(b_raw)))
    return cbor.encode({"v": 1, "a": first, "b": second})


def verify_split(raw: bytes, run_object: Mapping[str, Any], *, fragment: int | None = None) -> dict[str, Any] | None:
    """Evidence of a split, or None when ``raw`` is not that. Evidence is two grants that both verify
    against this run's validators and contradict each other: the same (fragment, term) with different
    payloads, or grant B naming as its predecessor at A's term another payload than A's. Nobody can
    make it up: it takes validator signatures on both. Returns ``{fragment, term, a, b}`` (``term``:
    the term from which the fragment is stopped)."""
    from mesh.wire import cbor

    try:
        if not isinstance(raw, (bytes, bytearray)) or not 0 < len(raw) <= 4 * MAX_GRANT_BYTES:
            return None
        doc = cbor.decode(bytes(raw), max_size=4 * MAX_GRANT_BYTES)
        if type(doc) is not dict or set(doc) != {"v", "a", "b"} or doc["v"] != 1:
            return None
        a, b = verify_grant(doc["a"], run_object), verify_grant(doc["b"], run_object)
    except Exception:  # noqa: BLE001 - not evidence
        return None
    if a["fragment"] != b["fragment"] or (fragment is not None and a["fragment"] != int(fragment)):
        return None
    for one, other in ((a, b), (b, a)):
        if one["term"] == other["term"] and one["payload_sha256"] != other["payload_sha256"]:
            return {"fragment": a["fragment"], "term": int(one["term"]), "a": bytes(doc["a"]), "b": bytes(doc["b"])}
        if other["prev_term"] == one["term"] and other["prev_sha256"] != one["payload_sha256"]:
            return {"fragment": a["fragment"], "term": int(one["term"]), "a": bytes(doc["a"]), "b": bytes(doc["b"])}
    return None


def read_split(store, run_object: Mapping[str, Any], fragment: int) -> dict[str, Any] | None:
    """The verified split evidence the store holds for ``fragment`` (None: none, or a row that proves nothing)."""
    row, _rev = store.get(SPLIT_KEY.format(run_id=str(run_object["run_id"]), fragment=int(fragment)))
    return None if row is None else verify_split(bytes(row.value), run_object, fragment=int(fragment))


def publish_split(store, run_object: Mapping[str, Any], a_raw: bytes, b_raw: bytes) -> bool:
    """Write the evidence for everybody else (best effort: the detector has stopped already)."""
    from mesh.control.client import Put

    raw = split_evidence(a_raw, b_raw)
    found = verify_split(raw, run_object)
    if found is None:
        return False
    try:
        store.txn([], [Put(SPLIT_KEY.format(run_id=str(run_object["run_id"]), fragment=int(found["fragment"])), raw)])
        return True
    except Exception:  # noqa: BLE001
        return False


def read_grant(store, run_object: Mapping[str, Any], fragment: int) -> tuple[dict[str, Any] | None, bytes | None, int]:
    """The store's row for ``fragment``: (verified grant or None, its bytes, the row's revision; 0: no row).

    A row that does not verify is reported as no grant (its revision is kept, so a holder can
    replace it): the row is a hint, the signatures are the fact.
    """
    row, _rev = store.get(GRANT_KEY.format(run_id=str(run_object["run_id"]), fragment=int(fragment)))
    if row is None:
        return None, None, 0
    raw = bytes(row.value)
    try:
        return verify_grant(raw, run_object, fragment=int(fragment)), raw, int(row.mod_revision)
    except DynError:
        return None, None, int(row.mod_revision)


# ---------------------------------------------------------------------------------------------
# Where the validators' term listeners are: records each validator signs, in the control store
# ---------------------------------------------------------------------------------------------

def _url_ok(url: Any) -> bool:
    return (type(url) is str and 0 < len(url) <= MAX_SIGNER_URL and url.isascii() and url.isprintable()
            and url.startswith(("http://", "https://")) and " " not in url)


def announce_signer(store, run_object: Mapping[str, Any], *, validator_id: str, validator_seed: bytes, url: str,
                    issued_at_ms: int | None = None) -> None:
    from mesh.control import open_admission as OA
    from mesh.control.client import Put
    from mesh.wire import cbor

    vmap, _threshold = _validators(run_object)
    if vmap.get(str(validator_id)) != OA.public_from_seed(bytes(validator_seed)) or not _url_ok(url):
        raise DynError(DynStatus.REFUSED_BINDING, "term signer address: not this run's validator, or not an http(s) address")
    payload = {"v": 1, "run_id": str(run_object["run_id"]), "validator_id": str(validator_id), "url": str(url),
               "issued_at_ms": int(time.time_ns() // 1_000_000) if issued_at_ms is None else int(issued_at_ms)}
    body = cbor.encode(payload)
    raw = cbor.encode({"payload": payload, "sig": OA.sign_bytes(bytes(validator_seed), DOMAIN_SIGNER_ADDR + body)})
    store.txn([], [Put(SIGNER_ADDR_KEY.format(run_id=str(run_object["run_id"]), validator_id=str(validator_id)), raw)])


def read_signer_urls(store, run_object: Mapping[str, Any], *, newer_than: Mapping[str, int] | None = None) -> dict[str, tuple[str, int]]:
    """validator id -> (address, issued_at_ms), one point read per SEALED validator, each record
    verified against that validator's sealed key. A record that does not verify, names another
    validator, or is older than ``newer_than`` says for that validator is left out: whoever can write
    the store can take an address away (the home then has no quorum and no term) but cannot give one."""
    from nacl.signing import VerifyKey

    from mesh.wire import cbor

    vmap, _threshold = _validators(run_object)
    run_id = str(run_object["run_id"])
    out: dict[str, tuple[str, int]] = {}
    for vid in sorted(vmap):
        try:
            row, _rev = store.get(SIGNER_ADDR_KEY.format(run_id=run_id, validator_id=vid))
            if row is None or len(row.value) > 2048:
                continue
            doc = cbor.decode(bytes(row.value), max_size=2048)
            payload, sig = doc["payload"], doc["sig"]
            VerifyKey(vmap[vid]).verify(DOMAIN_SIGNER_ADDR + cbor.encode(payload), bytes(sig))
            if (set(payload) != {"v", "run_id", "validator_id", "url", "issued_at_ms"} or payload["v"] != 1
                    or payload["run_id"] != run_id or payload["validator_id"] != vid or not _url_ok(payload["url"])
                    or type(payload["issued_at_ms"]) is not int):
                continue
            if newer_than is not None and payload["issued_at_ms"] < int(newer_than.get(vid, 0)):
                continue
            out[vid] = (payload["url"], payload["issued_at_ms"])
        except Exception:  # noqa: BLE001 - that validator has no usable address record
            continue
    return out


# ---------------------------------------------------------------------------------------------
# One validator
# ---------------------------------------------------------------------------------------------

class TermSigner:
    """One validator's rule for term claims. Holds ONE validator seed and one durable record file.

    ``state_path`` is required: a validator that forgot what it signed could sign a second holder
    for a term whenever the store's row is also gone. The record is written and synced before the
    signature is returned.

    The signer never makes its record file out of nothing. At genesis the operator writes it
    (``write_operator_floor(path, run_object, 0)``: "nothing was granted yet"). A signer that starts
    and finds no file cannot know what it signed before, and does not guess: it is RECOVERING, signs
    nothing and answers no question, until it holds the floors of enough other validators that one
    of them remembers any grant it may itself have signed (``n - threshold + 1`` of the others, none
    of them recovering; their answers are signed and fresh; the store's rows only raise the result),
    or until the operator gives it a floor file. What it learns it writes down as floors: every term
    at or below a floor is refused to everyone.
    """

    def __init__(self, run_object: Mapping[str, Any], *, validator_id: str, validator_seed: bytes, state_path: str,
                 store: Any = None, clock_ms: Callable[[], int] | None = None) -> None:
        from mesh.control import open_admission as OA

        if not enabled(run_object):
            raise DynError(DynStatus.REFUSED_POLICY, "this run does not seal legacy_trunk_home.signed_terms")
        vmap, _threshold = _validators(run_object)
        self.run_object = dict(run_object)
        self.validator_id = str(validator_id)
        self._seed = bytes(validator_seed)
        if vmap.get(self.validator_id) != OA.public_from_seed(self._seed):
            raise DynError(DynStatus.REFUSED_SIGNATURE, "validator seed is not the sealed key of that validator id")
        if not state_path:
            raise ValueError("TermSigner needs a durable state_path")
        self._path = str(state_path)
        self._store = store
        self._clock_ms = clock_ms or (lambda: int(time.time_ns() // 1_000_000))
        self._lock = threading.Lock()
        self._signed: dict[int, dict[str, Any]] = {}
        self._floors: dict[int, int] = {}       # fragment -> every term at or below is refused (learned or given)
        self._min_term = 0                      # the same for every fragment (the operator's floor)
        self._split: dict[int, dict[str, Any]] = {}   # fragment -> {"term", "a", "b"}: stopped, with the evidence
        self._seen: dict[int, dict[str, Any]] = {}    # fragment -> the newest verified grant this validator has seen
        self.counters: dict[str, int] = {}
        self.recovering = True
        self._recover_tried = float("-inf")
        if os.path.exists(self._path):
            with open(self._path, "rb") as fh:
                doc = json.loads(fh.read(4 << 20).decode("utf-8"))
            if not isinstance(doc, dict) or doc.get("v") != 1 or doc.get("run_id") != self.run_object["run_id"]:
                raise DynError(DynStatus.REFUSED_STATE, "term signer record file is not this run's")
            self._signed = {int(k): dict(v) for k, v in doc["signed"].items()}
            self._floors = {int(k): int(v) for k, v in (doc.get("floors") or {}).items()}
            self._min_term = int(doc.get("min_term", 0))
            self._split = {int(k): dict(v) for k, v in (doc.get("split") or {}).items()}
            self._seen = {int(k): dict(v) for k, v in (doc.get("seen") or {}).items()}
            self.recovering = False

    def _hard_floor(self, fragment: int) -> int:
        return max(self._floors.get(int(fragment), 0), self._min_term)

    def _ready(self) -> bool:
        """False while recovering (after one more try to learn the other validators' floors)."""
        if not self.recovering:
            return True
        now = time.monotonic()
        with self._lock:
            if now - self._recover_tried < RECOVER_RETRY_S:
                return False
            self._recover_tried = now
        try:
            self.recover()
        except Exception:  # noqa: BLE001 - still recovering
            self._count("recover_failed")
        return not self.recovering

    def recover(self, ask_floors: Mapping[str, Callable[[bytes], bytes]] | None = None) -> None:
        """Leave the recovering state with the floors of the other validators, or raise.

        ``ask_floors`` (default: the validators' signed address records in the control store):
        validator id -> ``(nonce) -> signed floors bytes``. Needed: valid, fresh answers from at
        least ``n - threshold + 1`` OTHER validators that are not themselves recovering. Any grant
        this validator signed was signed by ``threshold - 1`` others too, so among that many others
        one remembers it. The maximum per fragment over every answer, and over the store's rows and
        term log where they verify, becomes this validator's floors, written down before it signs."""
        vmap, threshold = _validators(self.run_object)
        others = sorted(v for v in vmap if v != self.validator_id)
        need = len(vmap) - threshold + 1
        if ask_floors is None:
            if self._store is None:
                raise DynError(DynStatus.REFUSED_STATE, "recovering term signer has no control store to find the other validators")
            urls = read_signer_urls(self._store, self.run_object)
            ask_floors = {v: http_ask_floors(urls[v][0], run_object=self.run_object, asker_id=self.validator_id,
                                             asker_seed=self._seed) for v in others if v in urls}
        floors: dict[int, int] = {}
        min_term, answered = 0, 0
        tops: list[int] = []                    # per answer: the highest term it names anywhere
        for vid in others:
            one = ask_floors.get(vid)
            if one is None:
                continue
            try:
                nonce = os.urandom(16)
                doc = verify_floors(one(nonce), self.run_object, validator_id=vid, nonce=nonce)
            except Exception:  # noqa: BLE001 - no answer, recovering itself, or not that validator's signature
                continue
            answered += 1
            min_term = max(min_term, int(doc["min_term"]))
            tops.append(max([int(doc["min_term"]), *(int(t) for t in doc["floors"].values())]))
            for f, t in doc["floors"].items():
                floors[int(f)] = max(floors.get(int(f), 0), int(t))
        if answered < need:
            raise DynError(DynStatus.REFUSED_STATE,
                           f"recovering term signer has the floors of {answered} other validators, needs {need}")
        verified_top = 0
        if self._store is not None:
            n_fragments = int((self.run_object.get("legacy_trunk_home") or {}).get("n_fragments", 24))
            for f in range(min(n_fragments, MAX_FRAGMENTS)):
                try:
                    cur, _raw, _mod = read_grant(self._store, self.run_object, f)
                    if cur is not None:
                        floors[f] = max(floors.get(f, 0), int(cur["term"]))
                        verified_top = max(verified_top, int(cur["term"]))
                except Exception:  # noqa: BLE001 - the store only ever raises a floor
                    continue
        # ONE answer is not believed without bound. What every answer agrees is reached (the lowest of
        # their highest terms) and what the store's signed grants prove are facts; nothing this validator
        # ever signed is more than MAX_TERM_STEP above what it knew then. A floor far above that is one
        # validator's word: it is cut to the bound (a lying validator costs a step of the term space, not
        # the fragment), and counted.
        # (half a step: the other validators sign at most a whole step above what THEY know, so a term
        #  above this validator's cut floor is still one they sign)
        bound = min(MAX_TERM, max(verified_top, min(tops) if tops else 0) + MAX_TERM_STEP // 2)
        if min_term > bound or any(t > bound for t in floors.values()):
            self._count("recover_floor_cut")
        min_term = min(min_term, bound)
        floors = {f: min(t, bound) for f, t in floors.items()}
        with self._lock:
            self._floors, self._min_term = floors, min_term
            self._persist()
            self.recovering = False
        self._count("recovered")

    def floors_statement(self, nonce: bytes) -> bytes:
        """This validator's floors, signed, for a validator that lost its record (``recover``)."""
        from mesh.control import open_admission as OA
        from mesh.wire import cbor

        if not isinstance(nonce, (bytes, bytearray)) or len(nonce) != 16:
            raise TermRefused("floors: a 16 byte nonce is needed")
        if not self._ready():
            raise TermRefused("this validator is recovering its own floors")
        with self._lock:
            floors = {str(f): max(int(v["term"]), self._floors.get(f, 0)) for f, v in self._signed.items()}
            for f, t in self._floors.items():
                floors.setdefault(str(f), int(t))
            payload = {"v": 1, "run_id": str(self.run_object["run_id"]), "validator_id": self.validator_id,
                       "nonce": bytes(nonce), "min_term": int(self._min_term), "floors": floors}
        return cbor.encode({"payload": payload, "sig": OA.sign_bytes(self._seed, DOMAIN_FLOORS + cbor.encode(payload))})

    def _count(self, name: str) -> None:
        self.counters[name] = self.counters.get(name, 0) + 1

    def _persist(self) -> None:
        tmp = f"{self._path}.tmp"
        body = json.dumps({"v": 1, "run_id": self.run_object["run_id"], "min_term": int(self._min_term),
                           "floors": {str(k): int(v) for k, v in sorted(self._floors.items())},
                           "split": {str(k): v for k, v in sorted(self._split.items())},
                           "seen": {str(k): v for k, v in sorted(self._seen.items())},
                           "signed": {str(k): v for k, v in sorted(self._signed.items())}}, sort_keys=True).encode("utf-8")
        with open(tmp, "wb") as fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self._path)
        dfd = os.open(os.path.dirname(os.path.abspath(self._path)), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)

    def last_signed(self, fragment: int) -> dict[str, Any] | None:
        with self._lock:
            got = self._signed.get(int(fragment))
            return dict(got) if got else None

    def current(self, fragment: int) -> int:
        """The highest term this validator knows of for ``fragment``: its own record and the store's
        verified row. What a restarting home asks a quorum before it goes on at the term it held."""
        f = int(fragment)
        if not self._ready():
            raise TermRefused("this validator is recovering its floors and answers nothing yet")
        store_term = 0
        if self._store is not None:
            try:
                cur, _raw, _mod = read_grant(self._store, self.run_object, f)
                store_term = int(cur["term"]) if cur else 0
                self._observe(cur, _raw)
            except Exception:  # noqa: BLE001
                self._count("store_unavailable")
        self._refuse_if_split(f)
        with self._lock:
            last = self._signed.get(f)
            return max(int(last["term"]) if last else 0, store_term, self._hard_floor(f))

    def split(self, fragment: int) -> dict[str, Any] | None:
        with self._lock:
            got = self._split.get(int(fragment))
            return dict(got) if got else None

    def _note_split(self, fragment: int, term: int, a_raw: bytes, b_raw: bytes, detail: str) -> None:
        """Two grants that contradict each other for ``fragment``: stop it here (written down first),
        raise the alarm, and leave the evidence in the store for everybody else."""
        with self._lock:
            if int(fragment) not in self._split:
                self._split[int(fragment)] = {"term": int(term), "a": bytes(a_raw).hex(), "b": bytes(b_raw).hex()}
                try:
                    self._persist()
                except Exception:  # noqa: BLE001 - stopped in memory all the same
                    pass
        self._count("split_detected")
        _alarm_split(fragment, term, f"validator {self.validator_id}: {detail}")
        if self._store is not None:
            publish_split(self._store, self.run_object, a_raw, b_raw)

    def _observe(self, grant: Mapping[str, Any] | None, raw: bytes | None) -> None:
        """A verified grant this validator has come to see (the store's row, a claim's predecessor). It
        remembers the newest per fragment, on disk. One that contradicts the one remembered (the same
        term with another payload, or a predecessor that is not it) proves the validators granted a
        term twice: this validator is then one of the parties that saw both."""
        if grant is None or not raw:
            return
        f, term, digest = int(grant["fragment"]), int(grant["term"]), bytes(grant["payload_sha256"]).hex()
        with self._lock:
            seen = self._seen.get(f)
        clash = None
        if seen is not None:
            if int(seen["term"]) == term and seen["sha256"] != digest:
                clash = term
            elif int(grant["prev_term"]) == int(seen["term"]) and bytes(grant["prev_sha256"]).hex() != seen["sha256"]:
                clash = int(seen["term"])
            elif int(seen["prev_term"]) == term and seen["prev_sha256"] != digest:
                clash = term
        if clash is not None:
            self._note_split(f, clash, bytes.fromhex(seen["raw"]), bytes(raw),
                             f"a grant of term {term} contradicts the grant of term {int(seen['term'])} seen before")
            return
        if seen is None or term > int(seen["term"]):
            with self._lock:
                self._seen[f] = {"term": term, "sha256": digest, "prev_term": int(grant["prev_term"]),
                                 "prev_sha256": bytes(grant["prev_sha256"]).hex(), "raw": bytes(raw).hex()}
                try:
                    self._persist()
                except Exception:  # noqa: BLE001 - remembered in memory all the same
                    pass

    def _refuse_if_split(self, fragment: int) -> None:
        """``TermRefused`` when the fragment is stopped: by what this validator saw itself, or by
        evidence in the store that verifies (a row that proves nothing is ignored)."""
        f = int(fragment)
        with self._lock:
            known = self._split.get(f)
        if known is None and self._store is not None:
            try:
                found = read_split(self._store, self.run_object, f)
            except Exception:  # noqa: BLE001
                found = None
            if found is not None:
                self._note_split(f, found["term"], found["a"], found["b"], "evidence read from the control store")
                with self._lock:
                    known = self._split.get(f)
        if known is not None:
            self._count("refused_split")
            raise TermRefused(f"TRUNK_TERM_SPLIT: fragment {f} is stopped from term {int(known['term'])} on "
                              "(two grants contradict each other)")

    def _check_predecessor(self, payload: Mapping[str, Any], prev_grant: bytes | None, cur: Mapping[str, Any] | None,
                           cur_raw: bytes | None) -> None:
        """A claim names the grant it follows, and this validator signs only when it can VERIFY that
        grant: shown with the claim, or held by the store's term log. Two verified grants that
        contradict each other here are a split: the fragment is stopped and nothing is signed."""
        f, prev_term, prev_sha = int(payload["fragment"]), int(payload["prev_term"]), bytes(payload["prev_sha256"])
        if prev_term == 0:
            if cur is not None:
                raise TermRefused(f"claim names no predecessor but fragment {f} has a grant at term {int(cur['term'])}",
                                  floor=int(cur["term"]) + 1)
            return
        shown = None
        if prev_grant is not None:
            try:
                shown = verify_grant(bytes(prev_grant), self.run_object, fragment=f)
            except DynError:
                shown = None
            if shown is not None and (int(shown["term"]) != prev_term or bytes(shown["payload_sha256"]) != prev_sha):
                shown = None
            if shown is not None:
                self._observe(shown, prev_grant)
                self._refuse_if_split(f)
        logged, logged_raw = None, None
        if self._store is not None:
            try:
                row, _rev = self._store.get(GRANT_LOG_KEY.format(run_id=str(self.run_object["run_id"]), fragment=f,
                                                                 term=prev_term))
                if row is not None:
                    logged_raw = bytes(row.value)
                    logged = verify_grant(logged_raw, self.run_object, fragment=f)
            except Exception:  # noqa: BLE001 - no usable log row
                logged, logged_raw = None, None
        for other, other_raw in ((logged, logged_raw), (cur, cur_raw)):
            if (shown is not None and other is not None and int(other["term"]) == prev_term
                    and bytes(other["payload_sha256"]) != prev_sha):
                self._note_split(f, prev_term, bytes(prev_grant), bytes(other_raw),
                                 f"the claim of home {int(payload['holder_id'])} follows a grant of term {prev_term} to home "
                                 f"{int(shown['holder_id'])}; the store holds one of that term to home {int(other['holder_id'])}")
                raise TermRefused(f"TRUNK_TERM_SPLIT: fragment {f} has two grants at term {prev_term}")
        if shown is None and not (logged is not None and bytes(logged["payload_sha256"]) == prev_sha):
            raise TermRefused(f"the grant of term {prev_term} this claim follows is neither shown nor in the term log")
        if cur is not None and int(cur["term"]) > prev_term:
            raise TermRefused(f"claim follows term {prev_term} but fragment {f} has a grant at term {int(cur['term'])}",
                              floor=int(cur["term"]) + 1)

    def current_statement(self, fragment: int, nonce: bytes) -> bytes:
        """``current(fragment)`` as a statement signed with this validator's key and bound to the
        asker's nonce: what a home is given, so that nobody between the two can change the number."""
        from mesh.control import open_admission as OA
        from mesh.wire import cbor

        if not isinstance(nonce, (bytes, bytearray)) or len(nonce) != 16:
            raise TermRefused("term statement: a 16 byte nonce is needed")
        f = int(fragment)
        if not 0 <= f < MAX_FRAGMENTS:
            raise TermRefused("term statement: no such fragment")
        payload = {"v": 1, "run_id": str(self.run_object["run_id"]), "validator_id": self.validator_id,
                   "fragment": f, "term": int(min(self.current(f), MAX_TERM)), "nonce": bytes(nonce)}
        return cbor.encode({"payload": payload, "sig": OA.sign_bytes(self._seed, DOMAIN_TERM_NOW + cbor.encode(payload))})

    def check_asker(self, ask: Any, *, what: str) -> None:
        """Refuse (``TermRefused``) a question that is not signed, now, by a key the run seals for the
        role that asks it: a trunk home (``what`` "term") or another validator (``what`` "floors").
        Checked before this validator signs anything for the asker."""
        from nacl.signing import VerifyKey

        from mesh.wire import cbor

        try:
            body, sig = ask["body"], bytes(ask["sig"])
            if (type(body) is not dict or set(body) != {"v", "run_id", "what", "who", "fragment", "nonce", "ts_ms"}
                    or body["v"] != 1 or body["what"] != str(what) or body["run_id"] != str(self.run_object["run_id"])
                    or type(body["who"]) is not str or type(body["fragment"]) is not int
                    or type(body["nonce"]) is not bytes or len(body["nonce"]) != 16 or type(body["ts_ms"]) is not int
                    or len(sig) != 64):
                raise ValueError("shape")
            if abs(self._clock_ms() - body["ts_ms"]) > CLAIM_SKEW_MS:
                raise ValueError("time")
            if what == "term":
                key = _sealed_home_key(self.run_object, int(body["who"]))
            else:
                vmap, _threshold = _validators(self.run_object)
                key = vmap.get(body["who"]) if body["who"] != self.validator_id else None
            if key is None:
                raise ValueError("no such key")
            VerifyKey(bytes(key)).verify(DOMAIN_TERM_ASK + cbor.encode(body), sig)
        except Exception:  # noqa: BLE001 - one reason for the caller
            self._count("refused_asker")
            raise TermRefused("the question is not signed by a key this run seals for its asker") from None

    def announce(self, url: str) -> None:
        """Write this validator's term listener address to the control store, signed with its key
        (``read_signer_urls`` is how a home finds the validators: no address is configured on a home)."""
        if self._store is None:
            raise DynError(DynStatus.REFUSED_STATE, "a term signer without a control store cannot announce its address")
        announce_signer(self._store, self.run_object, validator_id=self.validator_id, validator_seed=self._seed, url=url)

    def sign(self, payload_cbor: bytes, claim_sig: bytes, prev_grant: bytes | None = None) -> bytes:
        """This validator's signature over the grant payload, or ``TermRefused``. ``prev_grant``: the
        bytes of the grant the claim names as its predecessor (needed when the store's term log does
        not hold it)."""
        from nacl.signing import VerifyKey

        from mesh.control import open_admission as OA
        from mesh.wire import cbor

        if not self._ready():
            self._count("refused_recovering")
            raise TermRefused("this validator is recovering its floors and signs nothing yet")
        if not isinstance(payload_cbor, (bytes, bytearray)) or not 0 < len(payload_cbor) <= MAX_CLAIM_BYTES:
            self._count("refused_size")
            raise TermRefused("claim size invalid")
        if not isinstance(claim_sig, (bytes, bytearray)) or len(claim_sig) != 64:
            self._count("refused_signature")
            raise TermRefused("claim signature missing")
        payload_cbor = bytes(payload_cbor)
        try:
            payload = cbor.decode(payload_cbor, max_size=MAX_CLAIM_BYTES)
            if cbor.encode(payload) != payload_cbor:
                raise _reject("claim is not canonically encoded")
            payload = check_payload(self.run_object, payload)
        except DynError as exc:
            self._count("refused_payload")
            raise TermRefused(f"claim refused: {exc}") from None
        except Exception as exc:  # noqa: BLE001 - undecodable bytes
            self._count("refused_payload")
            raise TermRefused(f"claim is not CBOR: {type(exc).__name__}") from None
        # the caller: the home key the run seals for this holder (check_payload proved the key is that one)
        try:
            VerifyKey(payload["home_pubkey"]).verify(DOMAIN_CLAIM + payload_cbor, bytes(claim_sig))
        except Exception:  # noqa: BLE001
            self._count("refused_signature")
            raise TermRefused("claim is not signed by the sealed home key of its holder") from None
        fragment, term = payload["fragment"], payload["term"]
        digest = hashlib.sha256(payload_cbor).hexdigest()
        self._refuse_if_split(fragment)
        # the store's row only ever RAISES the floor (read outside the lock; a row that does not verify counts as none)
        store_term = 0
        cur, cur_raw = None, None
        if self._store is not None:
            try:
                cur, cur_raw, _mod = read_grant(self._store, self.run_object, fragment)
                store_term = int(cur["term"]) if cur else 0
            except Exception:  # noqa: BLE001 - the store does not answer: this validator's own record still holds
                self._count("store_unavailable")
        self._observe(cur, cur_raw)
        self._refuse_if_split(fragment)
        with self._lock:
            _again = self._signed.get(fragment)
            _same = bool(_again is not None and _again.get("sha256") == digest)
        if not _same:                                   # (the very claim this validator signed before needs no second look)
            try:
                self._check_predecessor(payload, prev_grant, cur, cur_raw)
            except TermRefused:
                self._count("refused_predecessor")
                raise
        with self._lock:
            last = self._signed.get(fragment)
            mine = int(last["term"]) if last else 0
            if (last is not None and term == mine and term > self._hard_floor(fragment)
                    and int(last["holder_id"]) == payload["holder_id"]
                    and last["home_pubkey"] == payload["home_pubkey"].hex()
                    and last.get("sha256") == digest):
                # the very claim this validator already signed, asked again (a lost answer): another
                # signature over the same bytes tells nobody anything new. A DIFFERENT claim of that
                # term, even for the same home, is refused below as a stale term: an honest validator
                # signs ONE payload a (fragment, term), so two grants of one term with different
                # payloads always mean that some validator signed twice.
                self._count("signed_again")
            else:
                floor = max(mine, store_term, self._hard_floor(fragment))
                if abs(self._clock_ms() - payload["issued_at_ms"]) > CLAIM_SKEW_MS:
                    self._count("refused_old_claim")
                    raise TermRefused("claim is too old or from the future", floor=floor + 1)
                if term <= floor:
                    self._count("refused_stale_term")
                    raise TermRefused(f"term {term} is not above {floor}", floor=floor + 1)
                if term > floor + MAX_TERM_STEP:
                    # not "the next term": a term far above everything this validator knows of is never
                    # signed (it would use the term space up, and nothing honest asks for it)
                    self._count("refused_term_too_far")
                    raise TermRefused(f"term {term} is more than {MAX_TERM_STEP} above {floor}", floor=floor + 1)
                self._signed[fragment] = {"term": term, "holder_id": payload["holder_id"],
                                          "home_pubkey": payload["home_pubkey"].hex(), "sha256": digest}
                try:
                    self._persist()
                except Exception:
                    # not durable: not signed (the in-memory entry stays, so this process never signs another
                    # holder for the term it may or may not have recorded)
                    self._count("refused_not_durable")
                    raise TermRefused("this validator could not record the claim durably") from None
                self._count("signed")
        return OA.sign_bytes(self._seed, DOMAIN_GRANT + payload_cbor)


def write_operator_floor(path: str, run_object: Mapping[str, Any], floor: int) -> None:
    """The operator's step, the only way a term signer's record file comes to exist without the
    signer having written it: at genesis with ``floor`` 0 ("nothing was granted yet"), and for a
    validator that lost its file and cannot learn the other validators' floors, with a term at or
    above every term that may have been granted (every term up to it is then refused, for every
    fragment). Refuses to replace a file that exists."""
    if not enabled(run_object):
        raise DynError(DynStatus.REFUSED_POLICY, "this run does not seal legacy_trunk_home.signed_terms")
    if type(floor) is not int or not 0 <= floor <= MAX_TERM:
        raise _reject("operator floor out of range")
    body = json.dumps({"v": 1, "run_id": str(run_object["run_id"]), "min_term": int(floor), "floors": {}, "signed": {}},
                      sort_keys=True).encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(body)
        fh.flush()
        os.fsync(fh.fileno())


def verify_floors(raw: bytes, run_object: Mapping[str, Any], *, validator_id: str, nonce: bytes) -> dict[str, Any]:
    """Another validator's signed floors (``TermSigner.floors_statement``), fail closed."""
    from nacl.signing import VerifyKey

    from mesh.wire import cbor

    vmap, _threshold = _validators(run_object)
    if not isinstance(raw, (bytes, bytearray)) or not 0 < len(raw) <= (1 << 20):
        raise _reject("floors statement size invalid")
    doc = cbor.decode(bytes(raw), max_size=1 << 20)
    payload, sig = doc["payload"], doc["sig"]
    VerifyKey(vmap[str(validator_id)]).verify(DOMAIN_FLOORS + cbor.encode(payload), bytes(sig))
    if (set(payload) != {"v", "run_id", "validator_id", "nonce", "min_term", "floors"} or payload["v"] != 1
            or payload["run_id"] != str(run_object["run_id"]) or payload["validator_id"] != str(validator_id)
            or payload["nonce"] != bytes(nonce) or type(payload["min_term"]) is not int
            or type(payload["floors"]) is not dict or len(payload["floors"]) > MAX_FRAGMENTS):
        raise _reject("floors statement is not that validator's fresh answer")
    floors = {}
    for f, t in payload["floors"].items():
        if not (type(f) is str and f.isdigit() and type(t) is int and 0 <= t <= MAX_TERM):
            raise _reject("floors statement malformed")
        floors[int(f)] = t
    if not 0 <= payload["min_term"] <= MAX_TERM:
        raise _reject("floors statement malformed")
    return {"min_term": int(payload["min_term"]), "floors": floors}


def verify_term_statement(raw: bytes, run_object: Mapping[str, Any], *, validator_id: str, fragment: int,
                          nonce: bytes) -> int:
    """The term in a validator's signed answer (``TermSigner.current_statement``), fail closed: the
    sealed key of exactly that validator, this run, this fragment, the asker's own nonce, a term in range."""
    from nacl.signing import VerifyKey

    from mesh.wire import cbor

    vmap, _threshold = _validators(run_object)
    if not isinstance(raw, (bytes, bytearray)) or not 0 < len(raw) <= 1024:
        raise _reject("term statement size invalid")
    try:
        doc = cbor.decode(bytes(raw), max_size=1024)
        payload, sig = doc["payload"], doc["sig"]
        VerifyKey(vmap[str(validator_id)]).verify(DOMAIN_TERM_NOW + cbor.encode(payload), bytes(sig))
    except DynError:
        raise
    except Exception:  # noqa: BLE001
        raise _reject("term statement is not signed by that validator") from None
    if (type(payload) is not dict or set(payload) != {"v", "run_id", "validator_id", "fragment", "term", "nonce"}
            or payload["v"] != 1 or payload["run_id"] != str(run_object["run_id"])
            or payload["validator_id"] != str(validator_id) or payload["fragment"] != int(fragment)
            or payload["nonce"] != bytes(nonce) or type(payload["term"]) is not int
            or not 0 <= payload["term"] <= MAX_TERM):
        raise _reject("term statement is not that validator's fresh answer to this question")
    return int(payload["term"])


def signed_ask(run_object: Mapping[str, Any], *, what: str, who: str, seed: bytes, fragment: int, nonce: bytes,
               ts_ms: int | None = None) -> dict[str, Any]:
    """A question to a validator's term listener, signed by the asker: ``what`` "term" from the home
    ``who`` (its holder id, signed with its sealed home key) or "floors" from the validator ``who``."""
    from mesh.control import open_admission as OA
    from mesh.wire import cbor

    body = {"v": 1, "run_id": str(run_object["run_id"]), "what": str(what), "who": str(who), "fragment": int(fragment),
            "nonce": bytes(nonce), "ts_ms": int(time.time_ns() // 1_000_000) if ts_ms is None else int(ts_ms)}
    return {"body": body, "sig": OA.sign_bytes(bytes(seed), DOMAIN_TERM_ASK + cbor.encode(body))}


def _post_cbor(url: str, doc: Mapping[str, Any], *, timeout_s: float, limit: int) -> bytes:
    """One POST of a CBOR body to a validator's term listener; the raw answer (bounded). No redirect is
    followed and nothing in the answer is believed here: the caller verifies a signature."""
    import urllib.request

    from mesh.wire import cbor

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *_a, **_k):  # noqa: ANN002, ANN003
            return None

    req = urllib.request.Request(str(url), method="POST", data=cbor.encode(dict(doc)),
                                 headers={"Content-Type": "application/cbor"})
    with urllib.request.build_opener(_NoRedirect).open(req, timeout=float(timeout_s)) as resp:
        return resp.read(int(limit) + 1)


def http_ask_floors(url: str, *, run_object: Mapping[str, Any], asker_id: str, asker_seed: bytes,
                    timeout_s: float = 5.0) -> Callable[[bytes], bytes]:
    """``(nonce) -> signed floors bytes`` of the validator at ``url``, asked by validator ``asker_id``
    with a question signed by its own sealed key (the answer is verified by ``verify_floors``)."""
    base = str(url).rstrip("/")

    def one(nonce: bytes) -> bytes:
        ask = signed_ask(run_object, what="floors", who=str(asker_id), seed=asker_seed, fragment=0, nonce=nonce)
        return _post_cbor(f"{base}/v1/floors", ask, timeout_s=timeout_s, limit=1 << 20)

    return one


# ---------------------------------------------------------------------------------------------
# The home's side
# ---------------------------------------------------------------------------------------------

def claim(store, run_object: Mapping[str, Any], *, fragment: int, holder_id: int, home_seed: bytes,
          ask: Sequence[Callable[[bytes, bytes], tuple[str, bytes]]], floor: int = 0, attempts: int = 12,
          rng: random.Random | None = None, sleep: Callable[[float], None] = time.sleep) -> tuple[dict[str, Any], bytes]:
    """The grant under which home ``holder_id`` holds ``fragment``: (verified grant, its bytes).

    ``ask``: one callable per validator, ``(payload_cbor, claim_sig) -> (validator_id, signature)``,
    raising ``TermRefused`` (or anything) when that validator does not sign; each also carries
    ``.current(fragment) -> int``, the highest term that validator knows of (``http_ask`` makes
    both). ``floor``: the highest
    term this home has ever seen for the fragment (its own records), never gone below.

    The store's grant already names this home: it is returned (a restart keeps its term) only after
    a quorum of validators answered that they know of no higher term. Any quorum shares a validator
    with the quorum of every later grant, so a row somebody rolled back cannot send a deposed home
    back to work; with fewer than a quorum answering there is no term (``UNKNOWN_COMMIT``). Otherwise
    a term above everything seen is claimed, the quorum's signatures are collected and checked one
    by one against the sealed validator keys, and the grant is published by compare-and-swap.
    Raises ``DynError(UNKNOWN_COMMIT)`` when no quorum was reached in ``attempts`` tries.
    """
    from nacl.signing import VerifyKey

    from mesh.control import open_admission as OA
    from mesh.control.client import Cmp, Put
    from mesh.wire import cbor

    if not enabled(run_object):
        raise DynError(DynStatus.REFUSED_POLICY, "this run does not seal legacy_trunk_home.signed_terms")
    vmap, threshold = _validators(run_object)
    pub = OA.public_from_seed(bytes(home_seed))
    if _sealed_home_key(run_object, int(holder_id)) != pub:
        raise DynError(DynStatus.REFUSED_BINDING, "this home key is not the sealed key of that holder")
    run_id = str(run_object["run_id"])
    key = GRANT_KEY.format(run_id=run_id, fragment=int(fragment))
    rng = rng or random.Random()
    for one in ask:
        if not callable(getattr(one, "current", None)):
            raise TypeError("every validator of claim(ask=...) needs .current(fragment)")
    seen = int(floor)
    for attempt in range(max(1, int(attempts))):
        cur, cur_raw, mod = read_grant(store, run_object, fragment)
        if cur is not None:
            if cur["term"] >= seen and cur["holder_id"] == int(holder_id) and cur["home_pubkey"] == pub:
                known: list[int] = []
                for one in ask:
                    try:
                        known.append(int(one.current(int(fragment))))
                    except Exception:  # noqa: BLE001 - that validator does not answer
                        continue
                if len(known) >= threshold and quorum_affirms(known, threshold, cur["term"]):
                    return cur, cur_raw
                if len(known) < threshold:
                    sleep(rng.uniform(0.02, 0.05 * (attempt + 1)))
                    continue                            # no term without a quorum's answer
                seen = max(seen, quorum_known_term(known, threshold))   # deposed while away: claim above
            seen = max(seen, int(cur["term"]))
        # ask before asking for signatures: with fewer than a quorum answering no claim can succeed, and a
        # claim signed by a minority only uses a term up; what they answer is also where to start from
        heard: list[int] = []
        for one in ask:
            try:
                heard.append(int(one.current(int(fragment))))
            except Exception:  # noqa: BLE001
                continue
        if len(heard) < threshold:
            sleep(rng.uniform(0.02, 0.05 * (attempt + 1)))
            continue
        # what a QUORUM knows, not the highest number anybody said: one validator answering 2**53-1 would
        # otherwise send this claim (and the fragment) to the end of the term space
        seen = max(seen, quorum_known_term(heard, threshold))
        term = seen + 1
        if term > MAX_TERM:
            raise DynError(DynStatus.REFUSED_STATE, f"fragment {int(fragment)} has no term left above {seen}")
        payload = build_payload(run_object, fragment=fragment, term=term, holder_id=holder_id, home_pubkey=pub,
                                prev=cur)
        payload_cbor = cbor.encode(payload)
        claim_sig = sign_claim(home_seed, payload_cbor)
        sigs: dict[str, bytes] = {}
        lowest_ok: list[int] = []
        _prev_kw = {"prev_grant": bytes(cur_raw)} if cur is not None and cur_raw else {}
        for one in ask:
            try:
                vid, sig = one(payload_cbor, claim_sig, **_prev_kw)
                VerifyKey(vmap[str(vid)]).verify(DOMAIN_GRANT + payload_cbor, bytes(sig))
            except TermRefused as exc:
                # one validator's refusal, and the floor it names, is its word alone: it counts as one
                # voice below (quorum_next_term), never as the term to jump to
                if 0 < int(exc.floor) <= MAX_TERM:
                    lowest_ok.append(int(exc.floor))
                continue
            except Exception:  # noqa: BLE001 - no answer, an unknown validator, a signature that does not verify
                continue
            sigs[str(vid)] = bytes(sig)
            lowest_ok.append(term)
        if len(sigs) < threshold:
            # another claimant holds part of the validators for this term (or validators are away): go above,
            # to the lowest term a quorum of those that answered would sign
            seen = max(seen, term, quorum_next_term(lowest_ok, threshold) - 1)
            sleep(rng.uniform(0.02, 0.05 * (attempt + 1)))
            continue
        raw = cbor.encode({"payload": payload, "signatures": [{"validator_id": v, "sig": sigs[v]} for v in sorted(sigs)]})
        grant = verify_grant(raw, run_object, fragment=fragment, min_term=term)
        log_key = GRANT_LOG_KEY.format(run_id=run_id, fragment=int(fragment), term=term)
        for _ in range(8):
            cmp = Cmp(key, "MOD", "EQUAL", mod) if mod else Cmp(key, "VERSION", "EQUAL", 0)
            res = store.txn([cmp], [Put(key, raw), Put(log_key, raw)])
            if getattr(res, "succeeded", False):
                return grant, raw
            cur, _cur_raw, mod = read_grant(store, run_object, fragment)
            if cur is not None and cur["term"] > term:
                break                                   # deposed before the first record: claim again, above
            if cur is not None and cur["term"] == term:
                _same_or_split(store, run_object, grant, raw, cur, _cur_raw)
                return grant, raw                       # the same grant
        seen = max(seen, term)
    raise DynError(DynStatus.UNKNOWN_COMMIT, f"no term grant for fragment {int(fragment)} after {int(attempts)} tries")


def claim_exact(store, run_object: Mapping[str, Any], *, fragment: int, term: int, holder_id: int, home_seed: bytes,
                ask: Sequence[Callable[[bytes, bytes], tuple[str, bytes]]]) -> tuple[dict[str, Any], bytes]:
    """The grant of exactly ``term`` for ``fragment`` to home ``holder_id``, or ``TermRefused``.

    What a home does with the term its relay answered a lease call with: that answer is a proposal.
    The home leads at ``term`` only when (1) a quorum of validators answers and none knows a higher
    term for the fragment, and (2) a quorum signs (fragment, term) over to this home's sealed key, or
    such a grant is already published. A validator signs a term for one home, so whatever a relay
    tells two homes, one of them ends here with ``TermRefused``.
    """
    from nacl.signing import VerifyKey

    from mesh.control import open_admission as OA
    from mesh.control.client import Cmp, Put
    from mesh.wire import cbor

    if not enabled(run_object):
        raise DynError(DynStatus.REFUSED_POLICY, "this run does not seal legacy_trunk_home.signed_terms")
    vmap, threshold = _validators(run_object)
    pub = OA.public_from_seed(bytes(home_seed))
    if _sealed_home_key(run_object, int(holder_id)) != pub:
        raise DynError(DynStatus.REFUSED_BINDING, "this home key is not the sealed key of that holder")
    fragment, term = int(fragment), int(term)
    if not 1 <= term <= MAX_TERM:
        raise TermRefused(f"term {term} out of range")
    known: list[int] = []
    for one in ask:
        try:
            known.append(int(one.current(fragment)))
        except Exception:  # noqa: BLE001 - that validator does not answer
            continue
    if len(known) < threshold:
        raise TermRefused(f"only {len(known)} of the {threshold} validators needed answered: no term without the authority")
    if not quorum_affirms(known, threshold, term):
        # Fewer than a quorum put the fragment at or below this term. (Not "somebody answered a higher
        # number": one validator, or one party between this home and it, would then stop every home.)
        top = quorum_known_term(known, threshold)
        raise TermRefused(f"fragment {fragment}: fewer than {threshold} validators put it at or below term {term} "
                          f"(a quorum knows {top})", floor=min(top, MAX_TERM - 1) + 1)
    run_id = str(run_object["run_id"])
    key = GRANT_KEY.format(run_id=run_id, fragment=fragment)
    log_key = GRANT_LOG_KEY.format(run_id=run_id, fragment=fragment, term=term)
    cur, cur_raw, mod = read_grant(store, run_object, fragment)
    if cur is not None and cur["term"] == term:
        if cur["holder_id"] == int(holder_id) and cur["home_pubkey"] == pub:
            return cur, cur_raw
        raise TermRefused(f"term {term} of fragment {fragment} is granted to home {cur['holder_id']}", floor=term + 1)
    if cur is not None and cur["term"] > term:
        raise TermRefused(f"fragment {fragment} has a grant at term {cur['term']}, above {term}", floor=int(cur["term"]) + 1)
    payload = build_payload(run_object, fragment=fragment, term=term, holder_id=holder_id, home_pubkey=pub, prev=cur)
    payload_cbor = cbor.encode(payload)
    claim_sig = sign_claim(home_seed, payload_cbor)
    sigs: dict[str, bytes] = {}
    lowest_ok: list[int] = []
    _prev_kw = {"prev_grant": bytes(cur_raw)} if cur is not None and cur_raw else {}
    for one in ask:
        try:
            vid, sig = one(payload_cbor, claim_sig, **_prev_kw)
            VerifyKey(vmap[str(vid)]).verify(DOMAIN_GRANT + payload_cbor, bytes(sig))
        except TermRefused as exc:
            if 0 < int(exc.floor) <= MAX_TERM:
                lowest_ok.append(int(exc.floor))
            continue
        except Exception:  # noqa: BLE001
            continue
        sigs[str(vid)] = bytes(sig)
        lowest_ok.append(term)
    if len(sigs) < threshold:
        raise TermRefused(f"term {term} of fragment {fragment} was not granted to home {int(holder_id)} "
                          f"({len(sigs)} of {threshold} signatures)", floor=quorum_next_term(lowest_ok, threshold))
    raw = cbor.encode({"payload": payload, "signatures": [{"validator_id": v, "sig": sigs[v]} for v in sorted(sigs)]})
    grant = verify_grant(raw, run_object, fragment=fragment, min_term=term)
    for _ in range(8):
        if cur is not None and cur["term"] > term:
            # a higher grant was published while this one was signed: this home is deposed already
            raise TermRefused(f"fragment {fragment} went to term {cur['term']}", floor=int(cur["term"]) + 1)
        cmp = Cmp(key, "MOD", "EQUAL", mod) if mod else Cmp(key, "VERSION", "EQUAL", 0)
        res = store.txn([cmp], [Put(key, raw), Put(log_key, raw)])
        if getattr(res, "succeeded", False):
            return grant, raw
        cur, _cur_raw, mod = read_grant(store, run_object, fragment)
        if cur is not None and cur["term"] == term:
            _same_or_split(store, run_object, grant, raw, cur, _cur_raw)
            return grant, raw
    raise DynError(DynStatus.UNKNOWN_COMMIT, f"term grant for fragment {fragment} could not be published")


def _same_or_split(store, run_object: Mapping[str, Any], grant: Mapping[str, Any], raw: bytes,
                   other: Mapping[str, Any], other_raw: bytes | None) -> None:
    """A home that could not publish its grant because the store holds one of the SAME term: the same
    grant, or the proof that the validators granted one term twice. In that case the home does not
    lead: the evidence is published, the alarm raised, ``TermSplit`` raised."""
    if bytes(other["payload_sha256"]) == bytes(grant["payload_sha256"]):
        return
    f, term = int(grant["fragment"]), int(grant["term"])
    _alarm_split(f, term, f"home {int(grant['holder_id'])} holds a grant of the term the store's grant gives to home "
                          f"{int(other['holder_id'])}")
    if other_raw:
        publish_split(store, run_object, raw, other_raw)
    raise TermSplit(f, term, "two homes hold a validator-signed grant of this term")


def claim_common(store, run_object: Mapping[str, Any], *, fragments: Sequence[int], holder_id: int, home_seed: bytes,
                 ask: Sequence[Callable[[bytes, bytes], tuple[str, bytes]]], floor: int = 0, attempts: int = 12,
                 sleep: Callable[[float], None] = time.sleep) -> tuple[int, dict[int, bytes]]:
    """ONE term for all of ``fragments`` (a home's lease has one term), chosen by the home from what
    the validators know and never from a number a relay named: one above the highest term a quorum
    knows of for any of the fragments (and above the store's verified grants and ``floor``). Returns
    ``(term, {fragment: grant bytes})`` once this home holds the grant of that term for every fragment.
    A refusal for any fragment makes the next try go one higher for all of them."""
    _vmap, threshold = _validators(run_object)
    frags = sorted({int(f) for f in fragments})
    if not frags:
        raise _reject("claim_common needs fragments")
    from mesh.control import open_admission as OA

    pub = OA.public_from_seed(bytes(home_seed))
    seen = int(floor)
    last: Exception | None = None
    for attempt in range(max(1, int(attempts))):
        answered_all = True
        mine: dict[int, tuple[int, bytes]] = {}      # fragments whose published grant names this home, affirmed
        for f in frags:
            heard: list[int] = []
            for one in ask:
                try:
                    heard.append(int(one.current(f)))
                except Exception:  # noqa: BLE001 - that validator does not answer
                    continue
            if len(heard) < threshold:
                answered_all = False
                break
            seen = max(seen, quorum_known_term(heard, threshold))
            cur, cur_raw, _mod = read_grant(store, run_object, f)
            if cur is not None:
                seen = max(seen, int(cur["term"]))
                if (cur["holder_id"] == int(holder_id) and cur["home_pubkey"] == pub and cur["term"] > int(floor)
                        and quorum_affirms(heard, threshold, cur["term"])):
                    mine[f] = (int(cur["term"]), bytes(cur_raw))
        if answered_all and len(mine) == len(frags) and len({t for t, _r in mine.values()}) == 1:
            # a restart: every fragment's published grant names this home at one term and a quorum of
            # validators affirms it for each. The home keeps its term.
            return next(iter(mine.values()))[0], {f: raw for f, (_t, raw) in mine.items()}
        if not answered_all:
            last = TermRefused("fewer than a quorum of validators answered: no term without the authority")
            sleep(min(1.0, 0.05 * (attempt + 1)))
            continue
        term = seen + 1
        if term > MAX_TERM:
            raise DynError(DynStatus.REFUSED_STATE, f"no term left above {seen}")
        got: dict[int, bytes] = {}
        try:
            for f in frags:
                _grant, raw = claim_exact(store, run_object, fragment=f, term=term, holder_id=holder_id,
                                          home_seed=home_seed, ask=ask)
                got[f] = raw
            return term, got
        except TermRefused as exc:
            last = exc
            # that term is used up for at least one fragment: all go above it, to the lowest term a quorum
            # of the validators that answered would sign
            seen = max(seen, term, min(int(exc.floor), MAX_TERM) - 1)
            sleep(min(1.0, 0.05 * (attempt + 1)))
    raise TermRefused(f"no common term for fragments {frags} after {int(attempts)} tries: {last}")


class HomeTermClaimer:
    """The home's term hook. ``claimer(fragments, proposed)`` returns THE TERM THIS HOME LEADS AT for
    all of ``fragments`` (it holds the validators' grant of that term for each) and raises
    (``TermRefused`` / ``DynError``) when it holds none.

    ``proposed`` is the number the relay answered the lease call with. It decides nothing: a relay
    is trusted to say whether the lease is free, not which term it is. The home keeps the term it
    holds grants for while a quorum of validators affirms it; a home that holds none claims the next
    term (``claim_common``); a home whose term a quorum no longer affirms is deposed: it forgets its
    grants and raises, and its next lease call claims anew."""

    def __init__(self, store, run_object: Mapping[str, Any], *, holder_id: int, home_seed: bytes,
                 ask: Sequence[Callable[[bytes, bytes], tuple[str, bytes]]] | None = None,
                 address_poll_s: float = 10.0) -> None:
        if not enabled(run_object):
            raise DynError(DynStatus.REFUSED_POLICY, "this run does not seal legacy_trunk_home.signed_terms")
        _validators(run_object)
        self._store, self.run_object = store, dict(run_object)
        self.holder_id, self._seed = int(holder_id), bytes(home_seed)
        # ``ask`` None (a real home): the validators are found through their signed address records in
        # the control store, read again at most every ``address_poll_s`` and never older than one held
        self._fixed = list(ask) if ask is not None else None
        self._addresses: dict[str, tuple[str, int]] = {}
        self._asks: dict[str, Any] = {}
        self._read_at = float("-inf")
        self._poll_s = float(address_poll_s)
        self.grants: dict[int, bytes] = {}       # fragment -> the grant bytes this home leads under
        self._last_term = 0                      # the highest term this home ever held (never claimed at or below again)

    def _validators_to_ask(self) -> list:
        if self._fixed is not None:
            return self._fixed
        now = time.monotonic()
        if now - self._read_at >= self._poll_s:
            self._read_at = now
            fresh = read_signer_urls(self._store, self.run_object,
                                     newer_than={v: t for v, (_u, t) in self._addresses.items()})
            for vid, (url, ts) in fresh.items():
                if self._addresses.get(vid, ("", -1))[0] != url:
                    self._asks[vid] = http_ask(url, run_object=self.run_object, validator_id=vid,
                                               holder_id=self.holder_id, home_seed=self._seed)
                self._addresses[vid] = (url, ts)
        return [self._asks[v] for v in sorted(self._asks)]

    def forget(self, fragments: Sequence[int]) -> None:
        """This home does not lead ``fragments`` (it released them, lost the lease, or was deposed):
        the grants it led under are no reason to lead again. Its next lease asks the validators anew."""
        for f in {int(x) for x in fragments}:
            raw = self.grants.pop(f, None)
            if raw is not None:
                try:
                    self._last_term = max(int(self._last_term), int(verify_grant(raw, self.run_object, fragment=f)["term"]))
                except DynError:
                    pass

    def held_term(self, fragments: Sequence[int]) -> int:
        """The one term this home holds a grant at for EVERY one of ``fragments`` (0: none, or not one term)."""
        terms = set()
        for f in sorted({int(x) for x in fragments}):
            raw = self.grants.get(f)
            if raw is None:
                return 0
            try:
                terms.add(int(verify_grant(raw, self.run_object, fragment=f)["term"]))
            except DynError:
                return 0
        return terms.pop() if len(terms) == 1 else 0

    def __call__(self, fragments: Sequence[int], term: int = 0) -> int:
        frags = sorted({int(x) for x in fragments})
        ask = self._validators_to_ask()
        _vmap, threshold = _validators(self.run_object)
        held = self.held_term(frags)
        if held:
            # A validator that did not ANSWER one question (no connection, no reply inside the bound) is not
            # asked again for the other fragments of this renewal: each further question would run into the
            # same bound (5 s a fragment: 40 s for eight fragments, more than a renewal period). The next
            # renewal asks it again. A validator that answered with a refusal was quick and is asked on.
            import urllib.error as _urlerr
            silent: set[int] = set()
            for f in frags:
                # the store's grant of the SAME term must be the one this home holds: another one is the
                # proof that the validators granted the term twice (this home then leads nothing)
                try:
                    cur, cur_raw, _mod = read_grant(self._store, self.run_object, f)
                except Exception:  # noqa: BLE001 - the store does not answer: the validators are still asked
                    cur, cur_raw = None, None
                if cur is not None and int(cur["term"]) == held:
                    try:
                        _same_or_split(self._store, self.run_object, verify_grant(self.grants[f], self.run_object, fragment=f),
                                       self.grants[f], cur, cur_raw)
                    except TermSplit:
                        self.forget(frags)
                        raise
                known: list[int] = []
                for one in ask:
                    if id(one) in silent:
                        continue
                    try:
                        known.append(int(one.current(f)))
                    except Exception as exc:  # noqa: BLE001 - that validator does not answer
                        if isinstance(exc, (OSError, TimeoutError)) and not isinstance(exc, _urlerr.HTTPError):
                            silent.add(id(one))
                        continue
                if len(known) < threshold:
                    raise TermRefused(f"only {len(known)} of the {threshold} validators needed answered: "
                                      "no term without the authority")
                if not quorum_affirms(known, threshold, held):
                    self.forget(frags)                      # deposed: this home leads nothing until it claims anew
                    raise TermRefused(f"fragment {f}: a quorum of validators no longer puts it at term {held} "
                                      f"(a quorum knows {quorum_known_term(known, threshold)})")
            return held
        floor = 0
        for f in frags:                                     # never at or below a term this home held before
            raw = self.grants.get(f)
            if raw is not None:
                try:
                    floor = max(floor, int(verify_grant(raw, self.run_object, fragment=f)["term"]))
                except DynError:
                    pass
        # (a term this very process held and gave up is not resumed: floor. A restarted process has no
        #  such memory and resumes the term the published grants name it at, if a quorum affirms it.)
        floor = max(floor, int(self._last_term))
        got_term, got = claim_common(self._store, self.run_object, fragments=frags, holder_id=self.holder_id,
                                     home_seed=self._seed, ask=ask, floor=floor)
        self.grants.update(got)
        self._last_term = max(int(self._last_term), int(got_term))
        return int(got_term)


def attach_to_home_transport(transport, run_object: Mapping[str, Any] | None, *, store, home_auth) -> bool:
    """Called for every trunk home where its relay transport is built. Does nothing unless the run
    seals ``legacy_trunk_home.signed_terms``; then the home's lease path asks the term authority (the
    validators are found through their signed address records in the control store: nothing about
    them is configured on the home), the home's record proofs carry its grant, and the records it
    replays from a relay are held to the grants. A home started without its key or a control store
    client refuses to start instead of believing its relay."""
    if not enabled(run_object):
        return False
    if home_auth is None or store is None:
        raise DynError(DynStatus.REFUSED_POLICY,
                       "legacy_trunk_home.signed_terms is sealed: a trunk home needs its home key and the control store")
    # Sealed validator rotation as well: the validators a home asks, and whose grants it accepts, are those
    # of the newest set of the signed chain in the control store, so this process follows the chain
    # (nothing happens in a run that does not seal rotation; a follower already started is kept).
    from mesh.control import validator_set as _validator_set
    _validator_set.follow_if_sealed(store, run_object)
    claimer = HomeTermClaimer(store, run_object, holder_id=int(home_auth.holder_id), home_seed=bytes(home_auth.seed))
    transport.use_term_grants(claimer)
    object.__setattr__(home_auth, "term_grants", claimer.grants)       # rides with every record proof it signs
    reader = getattr(transport, "_auth", None)
    if reader is not None and hasattr(reader, "term_grants"):
        reader.term_grants = GrantBook(run_object)                     # replay and adoption check the holder too
    return True


# ---------------------------------------------------------------------------------------------
# Readers: relays, learners, homes checking a peer
# ---------------------------------------------------------------------------------------------

class GrantBook:
    """What one process has VERIFIED about who holds which term. Never goes back; bounded.

    ``offer(raw)`` takes grant bytes from anywhere (the store, a relay's reply, a peer): the bytes
    prove themselves. ``allows`` is the question to ask before believing a record.
    """

    def __init__(self, run_object: Mapping[str, Any]) -> None:
        if not enabled(run_object):
            raise DynError(DynStatus.REFUSED_POLICY, "this run does not seal legacy_trunk_home.signed_terms")
        self.run_object = dict(run_object)
        self._lock = threading.Lock()
        # fragment -> term -> (holder id, home key, payload digest, prev term, prev digest, grant bytes)
        self._by_fragment: dict[int, dict[int, tuple[int, bytes, bytes, int, bytes, bytes]]] = {}
        self._newest: dict[int, tuple[int, bytes, int]] = {}     # fragment -> (term, grant bytes, issued_at_ms)
        self._split: dict[int, tuple[int, bytes, bytes]] = {}    # fragment -> (stopped from this term on, grant, grant)
        self.conflicts = 0

    def split(self, fragment: int) -> tuple[int, bytes, bytes] | None:
        """``(term, grant bytes, grant bytes)`` when this reader has seen two grants of ``fragment``
        that contradict each other: nothing of the fragment is believed from that term on."""
        with self._lock:
            return self._split.get(int(fragment))

    def _stop(self, f: int, term: int, a_raw: bytes, b_raw: bytes, detail: str) -> None:
        # (under the lock) never replaced by a later split at a higher term: the earliest stands
        first = int(f) not in self._split or int(term) < self._split[int(f)][0]
        if first:
            self._split[int(f)] = (int(term), bytes(a_raw), bytes(b_raw))
        self.conflicts += 1
        if first:
            _alarm_split(f, term, detail)

    def offer(self, raw: bytes) -> dict[str, Any]:
        """Verify and remember. Raises ``DynError`` on anything that is not a quorum-signed grant of this
        run, and ``TermSplit`` on a grant that contradicts one already held (the fragment is then stopped)."""
        grant = verify_grant(raw, self.run_object)
        f, term = grant["fragment"], grant["term"]
        entry = (int(grant["holder_id"]), bytes(grant["home_pubkey"]), bytes(grant["payload_sha256"]),
                 int(grant["prev_term"]), bytes(grant["prev_sha256"]), bytes(raw))
        with self._lock:
            terms = self._by_fragment.setdefault(f, {})
            had = terms.get(term)
            if had is not None and had[2] != entry[2]:
                # the validators granted one term twice (with two of three: one of them signed both):
                # never replace; stop the fragment from this term on
                self._stop(f, term, had[5], bytes(raw), f"two grants of term {term}: to home {had[0]} and to home {entry[0]}")
                raise TermSplit(f, term, "two grants of one term")
            # a grant names its predecessor; one held for that term that is another grant proves a second
            # grant of that term exists (the validators that signed this one verified its predecessor)
            before = terms.get(entry[3]) if entry[3] else None
            if before is not None and before[2] != entry[4]:
                self._stop(f, entry[3], before[5], bytes(raw),
                           f"the grant of term {term} follows another grant of term {entry[3]} than the one held")
                raise TermSplit(f, entry[3], "a grant follows another predecessor than the one held")
            for later_term, later in terms.items():
                if later[3] == term and later[4] != entry[2]:
                    self._stop(f, term, bytes(raw), later[5],
                               f"the grant held of term {later_term} follows another grant of term {term} than this one")
                    raise TermSplit(f, term, "a held grant follows another predecessor than this one")
            terms[term] = entry
            if term >= self._newest.get(f, (0, b"", 0))[0]:
                self._newest[f] = (term, bytes(raw), int(grant["issued_at_ms"]))
            if len(terms) > HISTORY_PER_FRAGMENT:
                # Bounded: the oldest terms go, but never the one just shown (a reader catching up
                # through a fragment's earlier terms is shown each term's grant with that term's
                # records, and must still hold it one line later, when it asks ``allows``).
                for old in [t for t in sorted(terms) if t != term][:len(terms) - HISTORY_PER_FRAGMENT]:
                    del terms[old]
        return grant

    def refresh_from_store(self, store, fragment: int) -> int:
        """Offer the store's row for ``fragment`` (ignored when it does not verify). Returns ``term(fragment)``."""
        row, _rev = store.get(GRANT_KEY.format(run_id=str(self.run_object["run_id"]), fragment=int(fragment)))
        if row is not None:
            try:
                self.offer(bytes(row.value))
            except DynError:
                pass
        try:
            found = read_split(store, self.run_object, int(fragment))      # evidence somebody else left: it proves itself
        except Exception:  # noqa: BLE001
            found = None
        if found is not None:
            with self._lock:
                if int(fragment) not in self._split:
                    self._stop(int(fragment), int(found["term"]), found["a"], found["b"], "evidence read from the control store")
        return self.term(fragment)

    def newest(self, fragment: int) -> tuple[int, bytes, int] | None:
        """(term, grant bytes, issued_at_ms) of the highest term verified for ``fragment``: what a relay
        hands on so that others can verify the term themselves."""
        with self._lock:
            return self._newest.get(int(fragment))

    def grant_bytes(self, fragment: int, term: int) -> bytes | None:
        """The verified grant of exactly (fragment, term) this process holds, as bytes (None: not held):
        what a relay hands on with a record of that term whose stored proof does not carry it."""
        with self._lock:
            got = self._by_fragment.get(int(fragment), {}).get(int(term))
            return None if got is None else bytes(got[5])

    def term(self, fragment: int) -> int:
        """The highest term verified for ``fragment`` (0: none yet)."""
        with self._lock:
            return max(self._by_fragment.get(int(fragment), {}), default=0)

    def holder(self, fragment: int, term: int | None = None) -> tuple[int, bytes] | None:
        with self._lock:
            terms = self._by_fragment.get(int(fragment), {})
            got = terms.get(max(terms) if term is None and terms else int(term or 0))
            return None if got is None else (got[0], got[1])

    def allows(self, fragment: int, term: int, home_pubkey: bytes) -> bool:
        """True only when a verified grant for exactly (fragment, term) names ``home_pubkey``, and the
        fragment is not stopped at that term (two grants that contradict each other, ``split``)."""
        with self._lock:
            stopped = self._split.get(int(fragment))
        if stopped is not None and int(term) >= stopped[0]:
            return False
        got = self.holder(fragment, int(term))
        return got is not None and got[1] == bytes(home_pubkey)


# ---------------------------------------------------------------------------------------------
# The validator's listener (one seed per process) and the home's caller
# ---------------------------------------------------------------------------------------------

def start_term_signer_http(signer: TermSigner, *, host: str = "127.0.0.1", port: int = 0, max_threads: int = 8):
    """One validator's term listener. Three calls, all ``POST`` with a small body, nothing else exists:

    ``/v1/sign-term``  JSON ``{"payload_cbor_b64", "claim_sig_b64"}``: the claim's signature by a sealed
                       home key is the caller's proof, checked before anything is recorded;
    ``/v1/term``       CBOR ``signed_ask(what="term")`` from a sealed home key: the validator's SIGNED
                       answer (``current_statement``), bound to the asker's nonce;
    ``/v1/floors``     CBOR ``signed_ask(what="floors")`` from another sealed validator: its signed floors.

    No answer is given, and nothing is signed, for a question that a sealed key did not sign. There is
    no unsigned term answer any more (``GET /v1/term?fragment=N`` is gone: 404).

    The server is the admission service's bounded one (``_BoundedThreadingHTTPServer``): one front
    thread reads every connection without blocking, bounded per connection in bytes and time, and a
    worker only ever sees a complete request; signing has its own class and worker pool, reads
    another, each with a bound on how much ONE ADDRESS may hold, so callers with no key cannot keep
    a home's claim or renewal waiting.
    """
    import base64
    import concurrent.futures
    import http.server

    from mesh.control.validator_admission_service import _BoundedThreadingHTTPServer, _RequestClass
    from mesh.wire import cbor

    paths = {"/v1/sign-term": "sign", "/v1/term": "read", "/v1/floors": "read"}

    class _Server(_BoundedThreadingHTTPServer):
        max_body_bytes = 4 * MAX_CLAIM_BYTES + 2 * MAX_GRANT_BYTES        # a claim and the grant it follows
        max_header_bytes = 4 * 1024
        idle_keepalive_s = 5.0
        max_front_conns = 256
        max_front_conns_per_addr = 16
        max_buffered_bytes = 4 * 1024 * 1024
        max_buffered_bytes_per_addr = 256 * 1024

        def __init__(self, addr) -> None:
            workers = max(8, int(max_threads))
            super().__init__(addr, _Handler, max_workers=workers)
            self._read_pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="term-read")
            sign = self._classes["default"]
            sign.name, sign.max_body = "sign", 4 * MAX_CLAIM_BYTES + 2 * MAX_GRANT_BYTES
            # one address holds at most a quarter of a class: a home's own calls come from its address
            sign.per_addr = max(2, sign.limit // 4)
            with self._class_lock:
                self._classes = {
                    "sign": sign,
                    "read": _RequestClass("read", self._read_pool, 4 * workers, max(2, workers), 2 * MAX_CLAIM_BYTES),
                }

        def _request_class(self, method, path, headers=()):  # noqa: ANN001
            return paths.get(path) if method == "POST" else None

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: D401, ANN001 - quiet
            pass

        def _send(self, code: int, raw: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj, sort_keys=True).encode("utf-8"))

        def do_GET(self):  # noqa: N802
            self.close_connection = True
            self._json(404, {"error": "not_found"})

        def do_POST(self):  # noqa: N802
            self.close_connection = True
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = -1
            if self.path not in paths or not 0 < n <= (4 * MAX_CLAIM_BYTES + (2 * MAX_GRANT_BYTES if self.path == "/v1/sign-term" else 0)):
                self._json(404 if self.path not in paths else 400, {"error": "not_found_or_invalid_length"})
                return
            body = self.rfile.read(n)
            if self.path == "/v1/sign-term":
                try:
                    doc = json.loads(body.decode("utf-8"))
                    payload_cbor = base64.b64decode(doc["payload_cbor_b64"], validate=True)
                    claim_sig = base64.b64decode(doc["claim_sig_b64"], validate=True)
                    prev_grant = (base64.b64decode(doc["prev_grant_b64"], validate=True)
                                  if doc.get("prev_grant_b64") else None)
                except Exception:  # noqa: BLE001
                    self._json(400, {"error": "malformed"})
                    return
                try:
                    sig = signer.sign(payload_cbor, claim_sig, prev_grant)
                except TermRefused as exc:
                    self._json(409, {"error": str(exc)[:200], "floor": int(exc.floor)})
                    return
                self._json(200, {"validator_id": signer.validator_id, "sig_b64": base64.b64encode(sig).decode("ascii")})
                return
            # the two questions: who asks is checked before this validator signs an answer
            what = "term" if self.path == "/v1/term" else "floors"
            try:
                ask = cbor.decode(body, max_size=2 * MAX_CLAIM_BYTES)
                signer.check_asker(ask, what=what)
                if what == "term":
                    raw = signer.current_statement(int(ask["body"]["fragment"]), bytes(ask["body"]["nonce"]))
                else:
                    raw = signer.floors_statement(bytes(ask["body"]["nonce"]))
            except TermRefused as exc:
                refused_asker = "not signed by a key" in str(exc)
                self._json(403 if refused_asker else 503, {"error": "refused_asker" if refused_asker else "recovering"})
                return
            except Exception:  # noqa: BLE001 - not CBOR, wrong shape
                self._json(400, {"error": "malformed"})
                return
            self._send(200, raw, "application/cbor")

    srv = _Server((str(host), int(port)))
    threading.Thread(target=srv.serve_forever, name=f"term-signer-{signer.validator_id}", daemon=True).start()
    return srv, f"http://{host}:{srv.server_address[1]}"


def http_ask(url: str, *, run_object: Mapping[str, Any], validator_id: str, holder_id: int, home_seed: bytes,
             timeout_s: float = 5.0) -> Callable[[bytes, bytes], tuple[str, bytes]]:
    """A validator of ``claim``'s ``ask`` list, reached at its listener by home ``holder_id``.

    ``.current(fragment)`` asks with a question signed by the home's own key and returns the term of
    the validator's SIGNED answer, verified here against the sealed key of ``validator_id`` and this
    call's nonce: a party between the home and the validator can drop the answer, not change it, and
    a listener that is not that validator can say nothing at all."""
    import base64
    import urllib.error
    import urllib.request

    base = str(url).rstrip("/")
    vid = str(validator_id)

    def one(payload_cbor: bytes, claim_sig: bytes, prev_grant: bytes | None = None) -> tuple[str, bytes]:
        doc = {"payload_cbor_b64": base64.b64encode(payload_cbor).decode("ascii"),
               "claim_sig_b64": base64.b64encode(claim_sig).decode("ascii")}
        if prev_grant:
            doc["prev_grant_b64"] = base64.b64encode(bytes(prev_grant)).decode("ascii")
        req = urllib.request.Request(
            f"{base}/v1/sign-term", method="POST", headers={"Content-Type": "application/json"},
            data=json.dumps(doc).encode("utf-8"))
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                doc = json.loads(resp.read(8192).decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 409:
                doc = json.loads(exc.read(8192).decode("utf-8"))
                # the floor is that listener's word: bounded here, and no caller jumps to it
                floor = doc.get("floor", 0)
                raise TermRefused(str(doc.get("error", "refused"))[:200],
                                  floor=floor if type(floor) is int and 0 <= floor <= MAX_TERM else 0) from None
            raise
        return vid, base64.b64decode(doc["sig_b64"])       # (the caller verifies it against that validator's sealed key)

    def current(fragment: int) -> int:
        nonce = os.urandom(16)
        ask = signed_ask(run_object, what="term", who=str(int(holder_id)), seed=home_seed, fragment=int(fragment),
                         nonce=nonce)
        raw = _post_cbor(f"{base}/v1/term", ask, timeout_s=timeout_s, limit=1024)
        return verify_term_statement(raw, run_object, validator_id=vid, fragment=int(fragment), nonce=nonce)

    one.current = current  # type: ignore[attr-defined]
    return one


# ---------------------------------------------------------------------------------------------
# Entry point: the operator's floor step and one validator's term signer process
# ---------------------------------------------------------------------------------------------

def _load_run_object(path: str) -> dict[str, Any]:
    """The run object from the signed envelope file every trusted process is started with."""
    from pathlib import Path

    from mesh.control import schema as S
    from mesh.wire import envelope

    return S.RUN_OBJECTS.decode(envelope.open_envelope(Path(path).read_bytes())["body"])


def main(argv: Sequence[str] | None = None) -> int:
    """``floor --run-object F --state FILE --term N``: the operator's floor file for one validator
    (0 at genesis). ``serve --run-object F --validator-id ID --seed-file F --state FILE
    --etcd-endpoints A,B,C [--etcd-cluster-id HEX] [--host H] [--port P]``: that validator's term
    signer; it announces its address in the control store and prints ``URL <address>``."""
    import argparse
    import signal

    ap = argparse.ArgumentParser(prog="python -m mesh.runtime.trunk_term_grant")
    sub = ap.add_subparsers(dest="cmd", required=True)
    fl = sub.add_parser("floor")
    fl.add_argument("--run-object", required=True)
    fl.add_argument("--state", required=True)
    fl.add_argument("--term", type=int, required=True)
    sv = sub.add_parser("serve")
    sv.add_argument("--run-object", required=True)
    sv.add_argument("--validator-id", required=True)
    sv.add_argument("--seed-file", required=True)
    sv.add_argument("--state", required=True)
    sv.add_argument("--etcd-endpoints", required=True)
    sv.add_argument("--etcd-cluster-id", default="")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=0)
    args = ap.parse_args(argv)
    run_object = _load_run_object(args.run_object)
    if args.cmd == "floor":
        write_operator_floor(args.state, run_object, int(args.term))
        return 0
    from pathlib import Path

    from mesh.control.client import EtcdControlStore

    eps = [(e if "://" in e else f"http://{e}") for e in (x.strip() for x in args.etcd_endpoints.split(",")) if e]
    cid = int(args.etcd_cluster_id, 16) if args.etcd_cluster_id else None
    store = EtcdControlStore(eps, timeout=5.0, expected_cluster_id=cid)
    signer = TermSigner(run_object, validator_id=args.validator_id, validator_seed=Path(args.seed_file).read_bytes()[:32],
                        state_path=args.state, store=store)
    _srv, url = start_term_signer_http(signer, host=args.host, port=args.port)
    signer.announce(url)
    print(f"URL {url}", flush=True)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_a: stop.set())
    stop.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
