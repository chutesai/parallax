"""Validator rotation: the validator set as a signed chain that every verifier follows.

The run object seals the validator set of the ceremony (``validator_quorum``). Without the sealed
key ``validator_quorum.rotation`` nothing in this module is used and that set holds for the life of
the run: a validator whose key or host is lost can never be replaced.

With the key, the sealed set is sequence 0 of a chain. A LINK is a record

    {v, run_id, run_genesis_id, lineage_id, seq, prev_digest, threshold, validators,
     added, removed, effective_unix_ms}

signed by a threshold of the validators of the PREVIOUS sequence AND by an operator key the run
seals (``validator_quorum.rotation.operator_pubkeys``): the validators answer for the step, the
operator for the decision to make it. A run that seals rotation without an operator key can make
and accept no link at all. One step may take one key out
and put one key in, never more, so a quorum of the old set always shares a member with the new
set; the threshold never changes; a validator id or a public key that was ever in the chain can
never come back with another key or id. Links live in the control store under
``/<run_id>/validator-set/link/<seq>`` (create only: a second, different link at a sequence that
is taken is refused by the store transaction, by every signer and by every follower).

Verifying a validator quorum (``Chain.verify_envelope``, called by
``open_admission.verify_validator_quorum``): the signers must all belong to ONE set of the chain
and meet its threshold. The newest set is always acceptable. An older set K is acceptable only for
a record whose own signed time is before the time at which set K+1 took effect, so records issued
before a rotation stay valid for as long as they otherwise are, and a key that was rotated out
cannot count towards anything issued afterwards (a quorum of an old set needs an honest member of
it, and honest validators refuse to sign a record whose time is not their present; see
``check_fresh``). The time is the record's own word, so a quorum of an older set must also
include at least ONE signer that is still a validator of the newest set: a record signed only by
keys that were rotated out is refused whatever time it names. A verifier's chain only grows.

What that leaves, stated: a record under an older set needs one signer of the current set, not a
threshold of them. One current validator that lies about time, together with one rotated-out key,
can therefore date a record before a rotation (without rotation that takes two current keys).
Closing that means records signed under an older set stop counting at the rotation and are issued
again by the new set: not built. And a verifier that is shown fewer links than exist (a new learner
held back by its relay, a process whose store was rolled back) takes an older set for the newest:
nothing but a high-water mark on disk, which is not built either, tells it otherwise.

Each validator process holds one key. The operator's command (``python -m
mesh.control.validator_set rotate``) holds none: it builds the next link, asks the CURRENT
validators to sign it over their own HTTPS endpoints and commits the result.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import ssl
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from mesh.wire import cbor, ed25519, ids
from mesh.wire.status import DynError, DynStatus as D

DOMAIN_LINK = b"mesh.validator_set.link.v1\x00"
DOMAIN_LINK_OPERATOR = b"mesh.validator_set.link.operator.v1\x00"
OPERATOR_KEYS = "operator_pubkeys"
DOMAIN_ENDPOINT = b"mesh.validator_set.endpoint.v1\x00"
ROTATION_KEY = "rotation"
MAX_LINKS_DEFAULT = 64
MAX_LINK_BYTES = 32 << 10
MAX_SIGN_SKEW_MS = 120_000
# the fields in which the records of this system carry the time they were issued
# (the last two are the admission log's: an entry's `timestamp_ms` and a head's `updated_at_ms`; every production signer
#  binds both to its own clock when it signs (its clock skew window). Without them the log a run wrote before a rotation
#  was judged by the newest set alone, and the coordinator admitted nobody after one.)
TIME_FIELDS = ("admitted_at_ms", "issued_at_ms", "issued_unix_ms", "revoked_at_ms", "created_at_ms",
               "time_unix_ms", "signed_at_ms", "effective_unix_ms", "timestamp_ms", "updated_at_ms",
               # (the admission log's abort record, bound to its signer's clock the same way)
               "aborted_at_ms")


def _require(cond: bool, status: D, detail: str = "") -> None:
    if not cond:
        raise DynError(status, detail)


def validate_rotation(value: Any) -> dict:
    """The sealed ``validator_quorum.rotation`` block: ``{"v": 1}`` with an optional ``max_links``
    and ``operator_pubkeys`` (1 to 8 distinct 32-byte keys: who may order a rotation; without it
    no link can be signed or accepted)."""
    _require(type(value) is dict and set(value) <= {"v", "max_links", OPERATOR_KEYS} and value.get("v") == 1,
             D.REFUSED_POLICY, "validator_quorum.rotation must be {v: 1[, max_links][, operator_pubkeys]}")
    if "max_links" in value:
        _require(type(value["max_links"]) is int and 1 <= value["max_links"] <= 1024,
                 D.REFUSED_POLICY, "validator_quorum.rotation.max_links 1..1024")
    if OPERATOR_KEYS in value:
        keys = value[OPERATOR_KEYS]
        _require(isinstance(keys, list) and 1 <= len(keys) <= 8
                 and all(type(k) is bytes and len(k) == 32 for k in keys) and len(set(keys)) == len(keys),
                 D.REFUSED_POLICY, "validator_quorum.rotation.operator_pubkeys: 1 to 8 distinct 32-byte keys")
    return value


RUN_OPERATOR_KEY = "halt_resume_pubkey"        # in legacy_trunk_home: the run's ONE operator key


def run_operator_key(run_object: Any) -> bytes | None:
    """The run's operator key, when it seals one: ``legacy_trunk_home.halt_resume_pubkey``, the key a person
    resumes a halted trunk fragment with (design rulings of 2026-12-18, items 6 and 7: one dedicated
    operator key, separate from the root key, which is used once at genesis). The SAME key under the
    SAME pin orders a validator rotation: there is no second operator role. None when the run seals none,
    or a value that is not a 32 byte key (then no link can be ordered: ``operator_keys``)."""
    lth = run_object.get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    raw = lth.get(RUN_OPERATOR_KEY) if isinstance(lth, Mapping) else None
    if isinstance(raw, (bytes, bytearray)) and len(raw) == 32:
        return bytes(raw)
    if isinstance(raw, str) and len(raw) == 64:
        try:
            return bytes.fromhex(raw)
        except ValueError:
            return None
    return None


def operator_key_conflict(run_object: Any) -> str:
    """Why this run's rotation block and its operator key do not agree ("" when they do). A run that
    seals the operator key names the operator of a rotation by that pin alone: its rotation block
    carries no key list, or the list is exactly that one key. Called where a run object is judged
    (the production rule, the launch tool) and by ``operator_keys``, which then names nobody."""
    if not enabled(run_object):
        return ""
    lth = run_object.get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    if not (isinstance(lth, Mapping) and RUN_OPERATOR_KEY in lth):
        return ""
    pin = run_operator_key(run_object)
    if pin is None:
        return f"legacy_trunk_home.{RUN_OPERATOR_KEY} is not a 32 byte key"
    keys = run_object["validator_quorum"][ROTATION_KEY].get(OPERATOR_KEYS)
    if keys is None or (isinstance(keys, list) and [bytes(k) for k in keys if isinstance(k, (bytes, bytearray))] == [pin]
                        and len(keys) == 1):
        return ""
    return (f"validator_quorum.rotation.{OPERATOR_KEYS} names another operator than the run's operator key "
            f"(legacy_trunk_home.{RUN_OPERATOR_KEY}): one operator key, one pin")


def operator_keys(run_object: Any) -> tuple[bytes, ...]:
    """The operator keys that may order a rotation; empty when none is sealed (then no link is valid).
    A run that seals its operator key (``run_operator_key``) has exactly that one; a rotation block of
    such a run that names any other key names nobody. A run without it (proof runs made before the
    ruling) keeps the list of its rotation block."""
    if not enabled(run_object):
        return ()
    lth = run_object.get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    if isinstance(lth, Mapping) and RUN_OPERATOR_KEY in lth:
        pin = run_operator_key(run_object)
        return () if (pin is None or operator_key_conflict(run_object)) else (pin,)
    keys = run_object["validator_quorum"][ROTATION_KEY].get(OPERATOR_KEYS) or ()
    return tuple(bytes(k) for k in keys if type(k) is bytes and len(k) == 32)


def sign_link_operator(payload: dict, operator_seed: bytes) -> dict:
    """The operator's order of one link: ``{"pubkey", "sig"}`` over the link's payload."""
    from mesh.control import open_admission as OA
    return {"pubkey": OA.public_from_seed(bytes(operator_seed)),
            "sig": OA.sign_bytes(bytes(operator_seed), DOMAIN_LINK_OPERATOR + cbor.encode(payload))}


def verify_link_operator(run_object: Mapping, payload: Any, operator: Any) -> bytes:
    """Refuse unless ``operator`` is the signature of a sealed operator key over exactly this payload."""
    keys = operator_keys(run_object)
    _require(bool(keys), D.REFUSED_POLICY,
             "this run seals no operator key for a rotation (legacy_trunk_home.halt_resume_pubkey, or "
             "validator_quorum.rotation.operator_pubkeys in a run without it): no validator set link can be made")
    _require(type(operator) is dict and set(operator) == {"pubkey", "sig"} and type(operator["pubkey"]) is bytes
             and len(operator["pubkey"]) == 32 and type(operator["sig"]) is bytes and len(operator["sig"]) == 64,
             D.REFUSED_SIGNATURE, "validator set link carries no operator signature")
    _require(bytes(operator["pubkey"]) in keys, D.REFUSED_SIGNATURE,
             "validator set link is signed by a key that is not a sealed operator key")
    try:
        ed25519.verify(bytes(operator["pubkey"]), DOMAIN_LINK_OPERATOR + cbor.encode(payload), bytes(operator["sig"]))
    except Exception as exc:
        raise DynError(D.REFUSED_SIGNATURE, f"invalid operator signature on the validator set link: {exc}") from None
    return bytes(operator["pubkey"])


def enabled(run_object: Any) -> bool:
    """True only when the run seals ``validator_quorum.rotation``."""
    if not isinstance(run_object, Mapping):
        return False
    vq = run_object.get("validator_quorum")
    return isinstance(vq, Mapping) and isinstance(vq.get(ROTATION_KEY), Mapping)


def _binding(run_object: Mapping) -> dict[str, str]:
    return {k: str(run_object[k]) for k in ("run_id", "run_genesis_id", "lineage_id")}


@dataclass(frozen=True)
class ValidatorSet:
    seq: int
    validators: tuple[tuple[str, bytes], ...]      # sorted by validator id
    threshold: int
    effective_unix_ms: int
    digest: bytes

    @property
    def vmap(self) -> dict[str, bytes]:
        return {vid: pub for vid, pub in self.validators}

    def pubkey_for_kid(self, kid: bytes) -> bytes | None:
        for _vid, pub in self.validators:
            if ids.kid(pub) == bytes(kid):
                return pub
        return None


def _entries(validators: Sequence[tuple[str, bytes]]) -> list[dict]:
    return [{"validator_id": vid, "pubkey": bytes(pub)} for vid, pub in sorted(validators)]


def sealed_set(run_object: Mapping) -> ValidatorSet:
    """Sequence 0: the set the run object seals."""
    vq = run_object["validator_quorum"]
    vals = tuple(sorted((str(e["validator_id"]), bytes(e["pubkey"])) for e in vq["validators"]))
    thr = int(vq["threshold"])
    body = {"v": 1, **_binding(run_object), "seq": 0, "threshold": thr, "validators": _entries(vals)}
    return ValidatorSet(0, vals, thr, 0, hashlib.sha256(DOMAIN_LINK + cbor.encode(body)).digest())


def build_link_payload(run_object: Mapping, prev: ValidatorSet, *, add: tuple[str, bytes] | None,
                       remove: str | None, effective_unix_ms: int | None = None) -> dict:
    """The next link after ``prev``: at most one validator in, at most one out."""
    vals = dict(prev.validators)
    if remove is not None:
        _require(remove in vals, D.REFUSED_POLICY, f"validator {remove!r} is not in the current set")
        del vals[remove]
    if add is not None:
        vid, pub = str(add[0]), bytes(add[1])
        _require(vid not in vals, D.REFUSED_POLICY, f"validator id {vid!r} is already in the set")
        vals[vid] = pub
    eff = int(time.time_ns() // 1_000_000) if effective_unix_ms is None else int(effective_unix_ms)
    return {
        "v": 1, **_binding(run_object), "seq": prev.seq + 1, "prev_digest": prev.digest,
        "threshold": prev.threshold, "validators": _entries(tuple(vals.items())),
        "added": "" if add is None else str(add[0]), "removed": "" if remove is None else str(remove),
        "effective_unix_ms": eff,
    }


def check_step(run_object: Mapping, prev: ValidatorSet, payload: Any) -> ValidatorSet:
    """The structural rules of one link (no signatures here). Returns the set it makes."""
    _require(type(payload) is dict and set(payload) == {
        "v", "run_id", "run_genesis_id", "lineage_id", "seq", "prev_digest", "threshold", "validators",
        "added", "removed", "effective_unix_ms"}, D.RECORD_REJECTED, "validator set link fields")
    _require(payload["v"] == 1, D.RECORD_REJECTED, "validator set link version")
    for k, v in _binding(run_object).items():
        _require(payload[k] == v, D.WRONG_RUN, f"validator set link {k} is of another run")
    _require(type(payload["seq"]) is int and payload["seq"] == prev.seq + 1, D.REFUSED_PREDECESSOR,
             f"validator set link sequence {payload['seq']!r} does not follow {prev.seq}")
    _require(payload["prev_digest"] == prev.digest, D.REFUSED_PREDECESSOR,
             "validator set link does not extend the set this verifier holds")
    _require(type(payload["threshold"]) is int and payload["threshold"] == prev.threshold, D.REFUSED_POLICY,
             "a validator set link may not change the threshold")
    eff = payload["effective_unix_ms"]
    _require(type(eff) is int and eff > prev.effective_unix_ms, D.REFUSED_PREDECESSOR,
             "validator set link takes effect before its predecessor")
    raw_vals = payload["validators"]
    _require(isinstance(raw_vals, list) and 1 <= len(raw_vals) <= 64, D.RECORD_REJECTED, "validator set size")
    vals: list[tuple[str, bytes]] = []
    for e in raw_vals:
        _require(type(e) is dict and set(e) == {"validator_id", "pubkey"} and type(e["validator_id"]) is str
                 and 1 <= len(e["validator_id"]) <= 64 and "/" not in e["validator_id"]
                 and type(e["pubkey"]) is bytes and len(e["pubkey"]) == 32, D.RECORD_REJECTED, "validator entry")
        vals.append((e["validator_id"], e["pubkey"]))
    _require([v for v, _ in vals] == sorted({v for v, _ in vals}), D.RECORD_REJECTED,
             "validators must be strictly sorted by unique id")
    _require(len({p for _, p in vals}) == len(vals), D.RECORD_REJECTED, "duplicate validator key")
    old, new = dict(prev.validators), dict(vals)
    gone = sorted(set(old) - set(new))
    come = sorted(set(new) - set(old))
    _require(all(new[v] == old[v] for v in set(old) & set(new)), D.REFUSED_POLICY,
             "a validator id may not change its key (take the id out and put a new id in)")
    _require(len(gone) <= 1 and len(come) <= 1, D.REFUSED_POLICY,
             f"one step replaces at most one validator (out {gone}, in {come})")
    _require(bool(gone) or bool(come), D.REFUSED_POLICY, "a validator set link must change the set")
    _require(payload["removed"] == (gone[0] if gone else "") and payload["added"] == (come[0] if come else ""),
             D.RECORD_REJECTED, "added/removed do not describe the change")
    if gone:
        _require(prev.threshold >= 2, D.REFUSED_POLICY,
                 "a key can be taken out only under a threshold of at least 2 (old quorums must overlap the new set)")
    _require(prev.threshold <= len(vals), D.REFUSED_POLICY, "the set would be smaller than its threshold")
    return ValidatorSet(int(payload["seq"]), tuple(vals), int(payload["threshold"]), int(eff),
                        hashlib.sha256(DOMAIN_LINK + cbor.encode(payload)).digest())


def sign_link_partial(payload: dict, seed: bytes) -> bytes:
    from mesh.control import open_admission as OA
    return OA.sign_bytes(seed, DOMAIN_LINK + cbor.encode(payload))


def assemble_link(payload: dict, partials: Mapping[str, bytes], operator: Mapping | None = None) -> bytes:
    """``operator``: ``sign_link_operator(payload, seed)``. A link without it is refused by every verifier."""
    doc = {"payload": payload,
           "signatures": [{"validator_id": str(v), "sig": bytes(s)} for v, s in sorted(partials.items())]}
    if operator is not None:
        doc["operator"] = {"pubkey": bytes(operator["pubkey"]), "sig": bytes(operator["sig"])}
    raw = cbor.encode(doc)
    _require(len(raw) <= MAX_LINK_BYTES, D.RECORD_REJECTED, "validator set link too large")
    return raw


def _verify_signers(vset: ValidatorSet, domain: bytes, payload: dict, signatures: Any) -> tuple[str, ...]:
    """Every signature must be of a member of ``vset`` and valid; at least its threshold of them."""
    _require(isinstance(signatures, list) and bool(signatures), D.REFUSED_SIGNATURE, "missing validator signatures")
    vmap = vset.vmap
    msg = domain + cbor.encode(payload)
    signers: list[str] = []
    for item in signatures:
        _require(type(item) is dict and set(item) == {"validator_id", "sig"}, D.REFUSED_SIGNATURE,
                 "malformed validator signature entry")
        vid, sig = item["validator_id"], item["sig"]
        _require(type(vid) is str and vid in vmap, D.REFUSED_SIGNATURE,
                 f"unknown validator signer {vid!r} (validator set sequence {vset.seq})")
        _require(type(sig) is bytes and len(sig) == 64, D.REFUSED_SIGNATURE, "validator sig must be 64 bytes")
        if signers:
            _require(vid > signers[-1], D.REFUSED_SIGNATURE, "validator signatures must be strictly sorted and unique")
        try:
            ed25519.verify(vmap[vid], msg, sig)
        except Exception as exc:
            raise DynError(D.REFUSED_SIGNATURE, f"invalid validator signature from {vid!r}: {exc}") from None
        signers.append(vid)
    _require(len(signers) >= vset.threshold, D.REFUSED_SIGNATURE,
             f"validator quorum not met: got {len(signers)} < {vset.threshold} (validator set sequence {vset.seq})")
    return tuple(signers)


def verify_link(run_object: Mapping, prev: ValidatorSet, raw: bytes) -> ValidatorSet:
    """A link is valid when it obeys the step rules, a sealed operator key ordered it and a
    threshold of ``prev`` signed it.  The operator's signature is checked first: a link nobody
    was entitled to order costs one signature check, whoever holds old validator keys."""
    _require(isinstance(raw, (bytes, bytearray)) and 0 < len(raw) <= MAX_LINK_BYTES, D.RECORD_REJECTED,
             "validator set link size")
    try:
        obj = cbor.decode(bytes(raw), max_size=MAX_LINK_BYTES)
    except Exception as exc:
        raise DynError(D.RECORD_REJECTED, f"validator set link is not canonical: {exc}") from None
    _require(type(obj) is dict and set(obj) in ({"payload", "signatures", "operator"}, {"payload", "signatures"}),
             D.RECORD_REJECTED, "validator set link must contain payload, signatures and operator")
    verify_link_operator(run_object, obj["payload"], obj.get("operator"))
    new = check_step(run_object, prev, obj["payload"])
    _verify_signers(prev, DOMAIN_LINK, obj["payload"], obj["signatures"])
    return new


def payload_time_ms(payload: Mapping) -> int | None:
    for name in TIME_FIELDS:
        value = payload.get(name)
        if type(value) is int and value > 0:
            return value
    return None


class Chain:
    """The verified sets of one run, oldest first. It only grows."""

    def __init__(self, run_object: Mapping):
        _require(enabled(run_object), D.REFUSED_POLICY, "validator rotation is not sealed for this run")
        self.run_object = dict(run_object)
        self.max_links = int(run_object["validator_quorum"][ROTATION_KEY].get("max_links", MAX_LINKS_DEFAULT))
        self._lock = threading.Lock()
        self._sets: list[ValidatorSet] = [sealed_set(run_object)]
        self._links: list[bytes] = []
        self.refused = 0
        self.follower: "Follower | None" = None

    @property
    def current(self) -> ValidatorSet:
        with self._lock:
            return self._sets[-1]

    @property
    def seq(self) -> int:
        return self.current.seq

    def sets(self) -> list[ValidatorSet]:
        with self._lock:
            return list(self._sets)

    def links(self) -> list[bytes]:
        with self._lock:
            return list(self._links)

    def extend(self, raw: bytes) -> bool:
        """Add the next link. True when it is new, False when it is the link already held at its
        sequence. A different link at a held sequence, a gap or an invalid link raises."""
        raw = bytes(raw)
        with self._lock:
            try:
                obj = cbor.decode(raw, max_size=MAX_LINK_BYTES)
                seq = obj["payload"]["seq"]
            except Exception as exc:
                self.refused += 1
                raise DynError(D.RECORD_REJECTED, f"validator set link is not canonical: {exc}") from None
            try:
                _require(type(seq) is int and seq >= 1, D.RECORD_REJECTED, "validator set link sequence")
                if seq <= len(self._links):
                    _require(self._links[seq - 1] == raw, D.REFUSED_PREDECESSOR,
                             f"a different validator set link is already held at sequence {seq}")
                    return False
                _require(seq == len(self._links) + 1, D.REFUSED_PREDECESSOR,
                         f"validator set link {seq} does not follow {len(self._links)}")
                _require(seq <= self.max_links, D.REFUSED_POLICY, "validator set chain is at its sealed length")
                new = verify_link(self.run_object, self._sets[-1], raw)
                held_ids = {vid: pub for s in self._sets for vid, pub in s.validators}
                held_keys = {pub: vid for vid, pub in held_ids.items()}
                for vid, pub in new.validators:
                    _require(held_ids.get(vid, pub) == pub and held_keys.get(pub, vid) == vid, D.REFUSED_POLICY,
                             "a validator id or key that was in the chain cannot return as another")
                last = dict(self._sets[-1].validators)
                for s in self._sets[:-1]:
                    for vid, _pub in s.validators:
                        _require(vid in last or vid not in dict(new.validators), D.REFUSED_POLICY,
                                 f"validator {vid!r} was taken out and cannot return")
            except DynError:
                self.refused += 1
                raise
            self._sets.append(new)
            self._links.append(raw)
            return True

    def extend_many(self, raws: Sequence[bytes]) -> int:
        return sum(1 for raw in raws if self.extend(raw))

    def verify_envelope(self, domain: bytes, envelope_obj: Any) -> tuple[dict, tuple[str, ...]]:
        """The quorum rule under rotation (module docstring)."""
        _require(type(envelope_obj) is dict and set(envelope_obj) == {"payload", "signatures"},
                 D.REFUSED_SIGNATURE, "validator envelope must contain payload and signatures")
        payload = envelope_obj["payload"]
        _require(type(payload) is dict, D.REFUSED_SIGNATURE, "envelope payload must be map")
        signers = self.judge(payload_time_ms(payload),
                             lambda vset: _verify_signers(vset, domain, payload, envelope_obj["signatures"]))
        return payload, signers

    def judge(self, record_time_ms: int | None, check) -> tuple[str, ...]:
        """The quorum rule under rotation for a record of ANY signature layout: ``check(vset)``
        returns the signers when a threshold of ``vset`` signed the record and raises ``DynError``
        otherwise. The newest set is tried first; an older set K only for a record whose own time
        is before the time set K+1 took effect, and then only when at least one of its signers is
        still a validator of the newest set. Returns the signers of the set that answered."""
        sets = self.sets()
        first: DynError | None = None
        t = record_time_ms
        current = sets[-1].vmap
        for k in range(len(sets) - 1, -1, -1):
            if k < len(sets) - 1 and (t is None or t >= sets[k + 1].effective_unix_ms):
                break            # an older set cannot sign for a time at or after its successor took effect
            try:
                signers = tuple(check(sets[k]))
            except DynError as exc:
                first = first or exc
                continue
            if k < len(sets) - 1 and not any(current.get(v) == sets[k].vmap[v] for v in signers):
                # The time is the RECORD's own word. Validators that were rotated out do not check it
                # (``check_fresh`` binds honest signers only): two of them could date a record before
                # their rotation for ever. A record under an older set therefore counts only when at
                # least one of its signers is still a validator of the current set (same id, same
                # key): that one signs only records of its own present. Signed by rotated-out keys
                # alone, a record is refused whatever time it names.
                first = DynError(                       # (the reason that names what happened wins)
                    D.REFUSED_SIGNATURE,
                    f"validator quorum of set sequence {sets[k].seq} is made of keys that were all rotated out "
                    f"(current sequence {sets[-1].seq})")
                continue
            return signers
        raise first if first is not None else DynError(D.REFUSED_SIGNATURE, "validator quorum not met")


_CHAINS: dict[str, Chain] = {}
_CHAINS_LOCK = threading.Lock()


def chain_for(run_object: Any) -> Chain | None:
    """This process's chain for the run (made at sequence 0 on first use); None when the run does
    not seal rotation."""
    if not enabled(run_object):
        return None
    key = str(run_object.get("run_genesis_id"))
    with _CHAINS_LOCK:
        chain = _CHAINS.get(key)
        if chain is None:
            chain = _CHAINS[key] = Chain(run_object)
        return chain


def forget_chains() -> None:
    """Tests only: a new process."""
    with _CHAINS_LOCK:
        for chain in _CHAINS.values():
            if chain.follower is not None:
                chain.follower.stop.set()
        _CHAINS.clear()


def verify_quorum(run_object: Mapping, domain: bytes, envelope_obj: Any, *, chain: "Chain | None" = None
                  ) -> tuple[dict, tuple[str, ...]]:
    """``open_admission.verify_validator_quorum`` for a run that seals rotation. A refusal makes
    the follower read the store once (a record signed under a link this process has not yet seen)
    before it stands. With ``chain`` (the chain of the cut a schema process is judging,
    ``chain_of_cut``) that chain alone decides and this process's own is neither read nor fed."""
    if chain is not None:
        return chain.verify_envelope(domain, envelope_obj)
    chain = chain_for(run_object)
    assert chain is not None
    return _once_more_after_new_links(run_object, chain, lambda: chain.verify_envelope(domain, envelope_obj))


def judge_quorum(run_object: Mapping, record_time_ms: int | None, check) -> tuple[str, ...]:
    """``Chain.judge`` on this process's chain, for records that are not quorum envelopes (ownership
    epochs, block writer fences: their own signature layout, the same rule). Like ``verify_quorum``
    a refusal stands only after this process looked once for links it has not yet seen."""
    chain = chain_for(run_object)
    assert chain is not None
    return _once_more_after_new_links(run_object, chain, lambda: chain.judge(record_time_ms, check))


def known_keys(run_object: Mapping) -> dict[str, bytes]:
    """Every validator id that is or was in the chain this process holds, with its key (an id never
    returns with another key, ``Chain.extend``)."""
    chain = chain_for(run_object)
    assert chain is not None
    return {vid: pub for vset in chain.sets() for vid, pub in vset.validators}


def judge_current(run_object: Mapping, check) -> tuple[str, ...]:
    """For records only the NEWEST set may answer for (ownership epochs and fences: they carry no
    time a validator vouches for): ``check(current_set, known_keys)`` returns the signers or raises.
    A refusal stands only after this process looked once for links it has not yet seen."""
    chain = chain_for(run_object)
    assert chain is not None
    return _once_more_after_new_links(run_object, chain, lambda: tuple(check(chain.current, known_keys(run_object))))


def _once_more_after_new_links(run_object: Mapping, chain: "Chain", attempt):
    try:
        return attempt()
    except DynError:
        if chain.follower is not None:
            if not chain.follower.refresh_soon():
                raise
        else:
            # a process with no control store (a learner): its links file, read again at most twice a second
            path, now = getattr(chain, "links_path", None), time.monotonic()
            if path is None or now - float(getattr(chain, "links_read_at", 0.0)) < 0.5:
                raise
            chain.links_read_at = now
            if feed_links_file(run_object, path) <= 0:
                raise
    return attempt()


def feed_links(run_object: Any, links: Any) -> int:
    """For a process with no control store (a learner): take links received over a connection it
    opened. Every link is verified from the sealed set, so the sender is not trusted; an invalid,
    forked or out-of-order link ends the feed and changes nothing. Returns how many were new.
    Nothing happens when the run does not seal rotation."""
    chain = chain_for(run_object)
    if chain is None or not isinstance(links, (list, tuple)):
        return 0
    added = 0
    for raw in links[:1024]:
        if not isinstance(raw, (bytes, bytearray)):
            break
        try:
            added += 1 if chain.extend(bytes(raw)) else 0
        except DynError:
            break
    return added


LINKS_FILE = "validator-set-links.cbor"       # beside a learner's admission record
DELIVERY_FIELD = "validator_set_links"        # in a supervisor's answer to its rank process


def describe_extra(run_object: Any) -> dict:
    """A learner's SUPERVISOR, answering its rank process's first question: the links this process
    holds (it was handed them with the admission and by its relays). The rank process is another
    process and judges the learner's own admission record before anything else: without the links
    it refuses a record that a validator put in later has signed. Empty when the run does not seal
    rotation or no link exists (the answer is then exactly what it was)."""
    chain = chain_for(run_object)
    links = [] if chain is None else chain.links()
    return {DELIVERY_FIELD: links} if links else {}


def take_delivered_links(run_object: Any, delivery: Any) -> int:
    """The RANK process's side of ``describe_extra``: take the links of the supervisor's answer.
    Each is verified from the sealed set (``feed_links``), so the answer is not trusted for them.
    Returns how many were new; nothing happens when the run does not seal rotation."""
    if not enabled(run_object) or not isinstance(delivery, Mapping):
        return 0
    return feed_links(run_object, delivery.get(DELIVERY_FIELD))


def links_b64(run_object: Any) -> list[str]:
    """The links this process holds, for a reply to a party that has no control store (a joining
    learner). Empty when the run does not seal rotation."""
    chain = chain_for(run_object)
    return [] if chain is None else [base64.b64encode(x).decode("ascii") for x in chain.links()]


def write_links_file(path: Any, links: Sequence[bytes]) -> None:
    """Keep the links a learner was handed with its admission, for its own later starts."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(cbor.encode({"v": 1, "links": [bytes(x) for x in links]}))
    tmp.replace(Path(path))


def feed_links_file(run_object: Any, path: Any) -> int:
    """A learner's start: take the links kept beside its admission record (``write_links_file``).
    Every link is verified from the sealed set, so the file is not trusted; a missing or unreadable
    file, or a run without rotation, changes nothing. Returns how many links were new."""
    if not enabled(run_object):
        return 0
    chain = chain_for(run_object)
    if chain is not None:
        # this process's source of links from now on: read again when a quorum does not verify
        # (``verify_quorum``), written again when a relay hands this process more (``keep_links``)
        chain.links_path = Path(path)
    try:
        doc = cbor.decode(Path(path).read_bytes(), max_size=64 * MAX_LINK_BYTES)
        links = doc["links"] if type(doc) is dict and doc.get("v") == 1 else None
    except Exception:  # noqa: BLE001 - no usable file
        return 0
    return feed_links(run_object, links)


def keep_links(run_object: Any) -> bool:
    """A learner's supervisor took links from a relay (``feed_links``): write what this process holds
    to its links file, so that its own later starts, and its rank process (which reads the file
    again when a quorum does not verify), hold them too. False when there is no file to keep them in."""
    chain = chain_for(run_object)
    path = getattr(chain, "links_path", None) if chain is not None else None
    if path is None or not chain.links():
        return False
    try:
        write_links_file(path, chain.links())
        return True
    except OSError:
        return False


def check_fresh(run_object: Any, issued_ms: int, *, now_ms: int | None = None) -> None:
    """A validator of a run that seals rotation signs only records issued at its own present: the
    rule that keeps a rotated-out key from counting is about the time IN the record."""
    if not enabled(run_object):
        return
    now = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
    _require(abs(int(issued_ms) - now) <= MAX_SIGN_SKEW_MS, D.REFUSED_BINDING,
             "record time is not this validator's present")


# ---------------------------------------------------------------------------------------------
# control store
# ---------------------------------------------------------------------------------------------

def link_prefix(run_id: str) -> str:
    return f"/{run_id}/validator-set/link/"


def link_key(run_id: str, seq: int) -> str:
    return f"{link_prefix(run_id)}{int(seq):08d}"


def endpoint_prefix(run_id: str) -> str:
    return f"/{run_id}/validator-set/endpoint/"


def read_links(store, run_object: Mapping) -> list[bytes]:
    rows, _rev = store.range_prefix(link_prefix(str(run_object["run_id"])))
    return [bytes(r.value) for r in sorted(rows, key=lambda r: r.key)]


# ---------------------------------------------------------------------------------------------
# the links in the certified cut
# ---------------------------------------------------------------------------------------------
# A relay's and a learner's sidecar judge every head in a schema process that holds no control store:
# what that process is shown is the cut the head certifies. The links are therefore ALSO rows of the
# members partition (``validator-set-link/<seq>``, the same bytes, written in the transaction that
# commits the link), the head publisher carries them in the cut of a run that seals rotation, and
# the schema process builds the chain from the rows of the cut it is judging: from the sealed set,
# every link verified. It keeps nothing between two cuts.

CUT_DOMAIN = "members"
CUT_PREFIX = "validator-set-link/"


def cut_key(seq: int) -> str:
    """The key of link ``seq`` inside the members partition."""
    return f"{CUT_PREFIX}{int(seq):08d}"


def cut_exports(run_object: Any, domain: str, key: str) -> bool:
    """True when ``(domain, key)`` is a validator set link row of the cut: only for a run that seals
    ``validator_quorum.rotation`` (absent: no such row is a row of any cut, as before)."""
    return domain == CUT_DOMAIN and isinstance(key, str) and key.startswith(CUT_PREFIX) and enabled(run_object)


def chain_of_cut(run_object: Mapping, link_rows: Mapping[str, bytes]) -> Chain:
    """The chain the rows of ONE cut make: a new chain from the sealed set, extended by the cut's
    link rows in order. The rows must be exactly sequences 1..n, each under its own key, each a
    valid link (ordered by the operator, signed by a quorum of the set before it). Raises otherwise.
    The chain belongs to the caller; this process's own chain (``chain_for``) is not touched."""
    chain = Chain(run_object)
    keys = sorted(k for k in link_rows if k.startswith(CUT_PREFIX))
    for n, key in enumerate(keys, start=1):
        _require(key == cut_key(n), D.REFUSED_PREDECESSOR,
                 f"validator set link rows of a cut must be sequences 1..n without a gap (found {key!r} at place {n})")
        _require(chain.extend(bytes(link_rows[key])), D.REFUSED_PREDECESSOR, f"validator set link row {key!r} repeats a link")
    return chain


def publish_link(store, run_object: Mapping, raw: bytes) -> int:
    """Commit a link at its sequence, create only, together with its row of the members cut (one
    transaction). The same link again is fine (and writes whichever of the two keys a tree before
    the row existed left out); a different one at a taken sequence is refused."""
    from mesh.control.client import Cmp, Put
    chain = Chain(run_object)
    chain.extend_many(read_links(store, run_object))
    chain.extend(raw)                                   # verifies it against everything committed
    raw = bytes(raw)
    seq = int(cbor.decode(raw)["payload"]["seq"])
    keys = [link_key(str(run_object["run_id"]), seq)]
    row_key = _cut_store_key(run_object, seq)
    if row_key is not None:
        keys.append(row_key)
    if not store.txn([Cmp(k, "VERSION", "EQUAL", 0) for k in keys], [Put(k, raw) for k in keys]).succeeded:
        for k in keys:
            row, _ = store.get(k)
            if row is None:
                store.txn([Cmp(k, "VERSION", "EQUAL", 0)], [Put(k, raw)])
                row, _ = store.get(k)
            _require(row is not None and bytes(row.value) == raw, D.REFUSED_PREDECESSOR,
                     f"a different validator set link is committed at sequence {seq}")
    return seq


def _cut_store_key(run_object: Mapping, seq: int) -> str | None:
    """The store key of the link's row in the members partition; None for a run whose id is not a
    control store partition id (unit fixtures: such a run has no cut)."""
    from mesh.control import schema as S
    try:
        return S.Partition(str(run_object["run_id"]), CUT_DOMAIN).key(cut_key(seq))
    except ValueError:
        return None


class Follower:
    """Keeps this process's chain equal to the committed one. Never shortens it."""

    def __init__(self, chain: Chain, store, *, interval_s: float = 2.0):
        self.chain, self.store, self.interval_s = chain, store, float(interval_s)
        self.stop = threading.Event()
        self.errors = 0
        self.last_error = ""
        self._last = 0.0
        self._gate = threading.Lock()
        self._thread: threading.Thread | None = None

    def refresh(self) -> int:
        with self._gate:
            self._last = time.monotonic()
            try:
                raws = read_links(self.store, self.chain.run_object)
            except Exception as exc:                  # the store is away: keep what is held
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                return 0
            added = 0
            for raw in raws:
                try:
                    added += 1 if self.chain.extend(raw) else 0
                except DynError as exc:
                    self.errors += 1
                    self.last_error = str(exc)
                    break
            return added

    def refresh_soon(self) -> bool:
        """Read the store now unless it was read in the last half second. True when the chain grew."""
        if time.monotonic() - self._last < 0.5:
            return False
        return self.refresh() > 0

    def start(self) -> "Follower":
        def loop() -> None:
            while not self.stop.wait(self.interval_s):
                self.refresh()
        self.refresh()
        self._thread = threading.Thread(target=loop, name="validator-set-follower", daemon=True)
        self._thread.start()
        return self


def follow_if_sealed(store, run_object: Any, *, interval_s: float = 2.0) -> Follower | None:
    """Start following the committed chain in this process; nothing when rotation is not sealed."""
    chain = chain_for(run_object)
    if chain is None or store is None:
        return None
    with _CHAINS_LOCK:
        if chain.follower is None:
            chain.follower = Follower(chain, store, interval_s=interval_s)
            start = True
        else:
            start = False
    if start:
        chain.follower.start()
    return chain.follower


def current_map(run_object: Mapping) -> tuple[dict[str, bytes], int] | None:
    """(validators, threshold) of the newest set this process holds; None without rotation."""
    chain = chain_for(run_object)
    if chain is None:
        return None
    cur = chain.current
    return cur.vmap, cur.threshold


# ---------------------------------------------------------------------------------------------
# where a validator is: a record signed with the validator's own key
# ---------------------------------------------------------------------------------------------

def build_endpoint_record(run_object: Mapping, *, validator_id: str, seed: bytes, urls: Mapping[str, str],
                          tls_sha256: bytes = b"", seq: int | None = None) -> bytes:
    from mesh.control import open_admission as OA
    body = {"v": 1, **_binding(run_object), "validator_id": str(validator_id),
            "pubkey": OA.public_from_seed(seed), "urls": {str(k): str(v) for k, v in sorted(urls.items())},
            "tls_sha256": bytes(tls_sha256),
            "seq": int(time.time_ns() // 1_000_000) if seq is None else int(seq)}
    return cbor.encode({"body": body, "sig": OA.sign_bytes(seed, DOMAIN_ENDPOINT + cbor.encode(body))})


def verify_endpoint_record(run_object: Mapping, vset: ValidatorSet, raw: bytes) -> dict:
    try:
        obj = cbor.decode(bytes(raw), max_size=8192)
        body, sig = obj["body"], obj["sig"]
    except Exception as exc:
        raise DynError(D.RECORD_REJECTED, f"validator endpoint record: {exc}") from None
    _require(type(body) is dict and set(body) == {"v", "run_id", "run_genesis_id", "lineage_id", "validator_id",
                                                 "pubkey", "urls", "tls_sha256", "seq"}, D.RECORD_REJECTED,
             "validator endpoint record fields")
    for k, v in _binding(run_object).items():
        _require(body[k] == v, D.WRONG_RUN, "validator endpoint record of another run")
    pub = vset.vmap.get(body["validator_id"])
    _require(pub is not None and pub == body["pubkey"], D.REFUSED_SIGNATURE,
             "validator endpoint record of a key that is not in the current set")
    _require(type(body["urls"]) is dict and len(body["urls"]) <= 8
             and all(type(k) is str and type(v) is str and len(v) <= 256 for k, v in body["urls"].items()),
             D.RECORD_REJECTED, "validator endpoint record urls")
    try:
        ed25519.verify(pub, DOMAIN_ENDPOINT + cbor.encode(body), sig)
    except Exception:
        raise DynError(D.REFUSED_SIGNATURE, "validator endpoint record signature") from None
    return body


def publish_endpoint(store, run_object: Mapping, raw: bytes) -> None:
    from mesh.control.client import Cmp, Put
    body = cbor.decode(bytes(raw))["body"]
    key = endpoint_prefix(str(run_object["run_id"])) + str(body["validator_id"])
    for _ in range(8):
        row, _ = store.get(key)
        if row is not None:
            try:
                if int(cbor.decode(bytes(row.value))["body"]["seq"]) >= int(body["seq"]):
                    return
            except Exception:
                pass
        cmp_ = Cmp(key, "VERSION", "EQUAL", 0) if row is None else Cmp(key, "MOD", "EQUAL", int(row.mod_revision))
        if store.txn([cmp_], [Put(key, bytes(raw))]).succeeded:
            return
    raise DynError(D.RETRY_UNAVAILABLE, "validator endpoint record: could not commit")


def read_endpoints(store, run_object: Mapping, vset: ValidatorSet) -> dict[str, dict]:
    """The verified endpoint records of the members of ``vset`` (others and invalid ones dropped)."""
    out: dict[str, dict] = {}
    rows, _rev = store.range_prefix(endpoint_prefix(str(run_object["run_id"])))
    for row in rows:
        try:
            body = verify_endpoint_record(run_object, vset, bytes(row.value))
        except DynError:
            continue
        out[body["validator_id"]] = body
    return out


# ---------------------------------------------------------------------------------------------
# the validator's side: sign the next link
# ---------------------------------------------------------------------------------------------

class LinkSigner:
    """What a validator process does when asked to sign a link. It holds its one key."""

    def __init__(self, run_object: Mapping, validator_id: str, seed: bytes, *, state_path: Path | None = None):
        from mesh.control import open_admission as OA
        self.run_object = dict(run_object)
        self.validator_id = str(validator_id)
        self._seed = bytes(seed)
        self._pub = OA.public_from_seed(self._seed)
        self.chain = chain_for(run_object)
        _require(self.chain is not None, D.REFUSED_POLICY, "validator rotation is not sealed for this run")
        # What this validator signed at each sequence must outlive the process: without it a
        # restarted validator signs a second, different link at a sequence it already signed.
        _require(state_path is not None, D.REFUSED_POLICY,
                 "a validator signs validator set links only with a durable record of what it signed (state_path)")
        self._state_path = Path(state_path)
        self._signed: dict[int, bytes] = {}
        self._lock = threading.Lock()
        if self._state_path.is_file():
            doc = json.loads(self._state_path.read_text(encoding="utf-8"))
            self._signed = {int(k): bytes.fromhex(v) for k, v in doc.get("signed", {}).items()}

    def _persist(self) -> None:
        import os
        tmp = Path(str(self._state_path) + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"signed": {str(k): v.hex() for k, v in self._signed.items()}}))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self._state_path)
        try:
            dfd = os.open(str(self._state_path.parent), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass

    def sign(self, held_links: Sequence[bytes], payload_cbor: bytes, *, operator: Mapping | None = None,
             now_ms: int | None = None) -> bytes:
        """Sign the proposed next link. ``operator`` is the operator's order of exactly this payload
        (``sign_link_operator``): checked FIRST, before anything the caller brought is looked at.
        ``held_links`` are the links already committed (the caller brings them; each is verified from
        the sealed set, so the caller is not trusted)."""
        _require(isinstance(payload_cbor, (bytes, bytearray)) and 0 < len(payload_cbor) <= MAX_LINK_BYTES,
                 D.RECORD_REJECTED, "validator set link size")
        try:
            payload = cbor.decode(bytes(payload_cbor), max_size=MAX_LINK_BYTES)
        except Exception as exc:
            raise DynError(D.RECORD_REJECTED, f"validator set link is not canonical: {exc}") from None
        verify_link_operator(self.run_object, payload, operator)
        _require(isinstance(held_links, (list, tuple)) and len(held_links) <= self.chain.max_links,
                 D.RECORD_REJECTED, "too many links")
        with self._lock:
            self.chain.extend_many(held_links)
            cur = self.chain.current
            _require(cur.vmap.get(self.validator_id) == self._pub, D.REFUSED_SIGNATURE,
                     "this validator is not in the current set")
            check_step(self.run_object, cur, payload)
            now = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
            _require(abs(int(payload["effective_unix_ms"]) - now) <= MAX_SIGN_SKEW_MS, D.REFUSED_BINDING,
                     "the link's effective time is not this validator's present")
            digest = hashlib.sha256(bytes(payload_cbor)).digest()
            seq = int(payload["seq"])
            _require(self._signed.get(seq, digest) == digest, D.REFUSED_PREDECESSOR,
                     f"this validator already signed a different link at sequence {seq}")
            if self._signed.get(seq) != digest:
                self._signed[seq] = digest
                self._persist()                       # on disk before the signature leaves
            return sign_link_partial(payload, self._seed)

    def handle_http(self, request: Mapping) -> dict:
        """Body of ``POST /sign-validator-set``: {payload_cbor_b64, links_b64: [...],
        operator: {pubkey_hex, sig_hex}}."""
        op = request.get("operator")
        try:
            operator = {"pubkey": bytes.fromhex(str(op["pubkey_hex"])), "sig": bytes.fromhex(str(op["sig_hex"]))}
        except Exception:
            raise DynError(D.REFUSED_SIGNATURE, "validator set link carries no operator signature") from None
        payload_cbor = base64.b64decode(request["payload_cbor_b64"])
        raw_links = request.get("links_b64", [])
        _require(isinstance(raw_links, list) and len(raw_links) <= self.chain.max_links, D.RECORD_REJECTED,
                 "too many links")
        # the operator's signature first; the links are decoded only for an order that verifies
        verify_link_operator(self.run_object, cbor.decode(payload_cbor, max_size=MAX_LINK_BYTES), operator)
        links = [base64.b64decode(x) for x in raw_links]
        sig = self.sign(links, payload_cbor, operator=operator)
        return {"ok": True, "validator_id": self.validator_id, "sig_hex": sig.hex()}


# ---------------------------------------------------------------------------------------------
# the operator's command
# ---------------------------------------------------------------------------------------------

def _pinned_post(url: str, doc: Mapping, *, tls_sha256: bytes | None, timeout_s: float = 10.0,
                 signer_tls: Any = None) -> tuple[int, dict]:
    parsed = urlparse(url)
    body = json.dumps(doc, sort_keys=True).encode()
    if parsed.scheme == "https" and signer_tls is not None:
        # The run's own TLS, as the admission coordinator dials a signer: only the run CA is trusted, the
        # signer's certificate must be bound to this run and carry the signer role, and the caller's client
        # certificate is presented (a signer of a run that seals mutual TLS answers nobody else).
        conn = signer_tls.connect(parsed.hostname, parsed.port or 443, timeout_s)
        try:
            conn.request("POST", parsed.path or "/", body=body,
                         headers={"Content-Type": "application/json", "Content-Length": str(len(body)),
                                  "Connection": "close"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return int(resp.status), json.loads(raw) if raw else {}
            except ValueError:
                return int(resp.status), {"error": raw}
        finally:
            conn.close()
    if parsed.scheme == "https":
        if tls_sha256 is None:
            # the pin is the only check of who answers: without one nothing would be verified
            raise ssl.SSLError(f"no TLS certificate pin for {url}: refusing an unverified https endpoint")
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            parsed.hostname, parsed.port or 443, timeout=timeout_s, context=ctx)
    else:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout_s)
    try:
        conn.connect()
        if parsed.scheme == "https":
            der = conn.sock.getpeercert(binary_form=True)             # type: ignore[union-attr]
            if tls_sha256 is not None and (not der or hashlib.sha256(der).digest() != bytes(tls_sha256)):
                raise ssl.SSLError(f"TLS certificate pin mismatch for {url}")
        conn.request("POST", parsed.path or "/", body=body,
                     headers={"Content-Type": "application/json", "Content-Length": str(len(body)),
                              "Connection": "close"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return int(resp.status), json.loads(raw) if raw else {}
        except ValueError:
            return int(resp.status), {"error": raw}
    finally:
        conn.close()


def plan_rotation(run_object: Mapping, held_links: Sequence[bytes], *, add: tuple[str, bytes] | None,
                  remove: str | None, effective_unix_ms: int | None = None) -> tuple[Chain, dict]:
    """The next link's payload on top of the committed chain, checked; nothing is signed or written."""
    chain = Chain(run_object)
    chain.extend_many(held_links)
    payload = build_link_payload(run_object, chain.current, add=add, remove=remove,
                                 effective_unix_ms=effective_unix_ms)
    new = check_step(run_object, chain.current, payload)
    seen = {vid: pub for s in chain.sets() for vid, pub in s.validators}
    if add is not None:
        _require(add[0] not in seen and bytes(add[1]) not in set(seen.values()), D.REFUSED_POLICY,
                 "the validator id or key to add was in the chain before")
    _require(len(new.validators) >= new.threshold, D.REFUSED_POLICY, "the set would be smaller than its threshold")
    return chain, payload


def collect_link_signatures(chain: Chain, payload: dict, validator_urls: Mapping[str, str] | Sequence[str], *,
                            tls_sha256: Mapping[str, bytes] | bytes | None = None,
                            timeout_s: float = 10.0, operator: Mapping | None = None,
                            signer_tls: Any = None) -> tuple[dict[str, bytes], dict[str, str]]:
    """Ask validators to sign ``payload``. Returns (signatures of members of the current set that
    verify, refusals or errors by url). Stops at nothing: every url is asked."""
    cur = chain.current
    msg = DOMAIN_LINK + cbor.encode(payload)
    req = {"payload_cbor_b64": base64.b64encode(cbor.encode(payload)).decode(),
           "links_b64": [base64.b64encode(x).decode() for x in chain.links()]}
    if operator is not None:
        req["operator"] = {"pubkey_hex": bytes(operator["pubkey"]).hex(), "sig_hex": bytes(operator["sig"]).hex()}
    urls = list(validator_urls.values()) if isinstance(validator_urls, Mapping) else list(validator_urls)
    sigs: dict[str, bytes] = {}
    errors: dict[str, str] = {}
    for url in urls:
        pin = tls_sha256.get(url) if isinstance(tls_sha256, Mapping) else tls_sha256
        try:
            code, doc = _pinned_post(url.rstrip("/") + "/sign-validator-set", req, tls_sha256=pin, timeout_s=timeout_s,
                                     signer_tls=signer_tls)
            if code != 200 or not doc.get("ok"):
                errors[url] = f"{code}: {doc.get('status', '')} {doc.get('error', '')}".strip()
                continue
            vid, sig = str(doc["validator_id"]), bytes.fromhex(str(doc["sig_hex"]))
            ed25519.verify(cur.vmap[vid], msg, sig)
            sigs[vid] = sig
        except Exception as exc:
            errors[url] = f"{type(exc).__name__}: {exc}"
    return sigs, errors


def rotate(store, run_object: Mapping, validator_urls: Sequence[str], *, add: tuple[str, bytes] | None,
           remove: str | None, tls_sha256: bytes | None = None, dry_run: bool = False,
           operator_seed: bytes | None = None, signer_tls: Any = None) -> dict:
    """The operator's rotation: plan, sign the order with the operator key, collect a threshold of
    the CURRENT validators' signatures, commit. Holds no validator key. Refuses unless enabled,
    valid, ordered by a sealed operator key and signed by a quorum."""
    _require(enabled(run_object), D.REFUSED_POLICY, "this run does not seal validator_quorum.rotation")
    _require(bool(operator_keys(run_object)), D.REFUSED_POLICY,
             "this run seals no validator_quorum.rotation.operator_pubkeys: no validator set link can be made")
    held = read_links(store, run_object)
    chain, payload = plan_rotation(run_object, held, add=add, remove=remove)
    report: dict[str, Any] = {"from_seq": chain.seq, "to_seq": int(payload["seq"]), "added": payload["added"],
                              "removed": payload["removed"], "threshold": int(payload["threshold"]),
                              "validators_after": [e["validator_id"] for e in payload["validators"]],
                              "dry_run": bool(dry_run)}
    if dry_run:
        return report
    _require(isinstance(operator_seed, (bytes, bytearray)) and len(operator_seed) == 32, D.REFUSED_SIGNATURE,
             "a rotation needs the operator's key (--operator-seed-file)")
    operator = sign_link_operator(payload, bytes(operator_seed))
    verify_link_operator(run_object, payload, operator)
    sigs, errors = collect_link_signatures(chain, payload, validator_urls, tls_sha256=tls_sha256, operator=operator,
                                           signer_tls=signer_tls)
    report["signed_by"] = sorted(sigs)
    report["not_signed"] = errors
    _require(len(sigs) >= chain.current.threshold, D.REFUSED_SIGNATURE,
             f"only {len(sigs)} of the {chain.current.threshold} current validators needed signed: {errors}")
    raw = assemble_link(payload, sigs, operator)
    report["committed_seq"] = publish_link(store, run_object, raw)
    report["link_sha256"] = hashlib.sha256(raw).hexdigest()
    return report


def _load_run_object(path: Path) -> dict:
    from mesh.control import schema as S
    from mesh.wire import envelope
    return S.RUN_OBJECTS.decode(envelope.open_envelope(Path(path).read_bytes())["body"])


def main(argv: Sequence[str] | None = None) -> int:
    from mesh.control.client import EtcdControlStore
    ap = argparse.ArgumentParser(description="validator set of a run that seals validator_quorum.rotation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    kg = sub.add_parser("keygen", help="make a validator key in its own file and print the public key (on the "
                                       "new validator's host: the operator never sees the seed)")
    kg.add_argument("--seed-file", type=Path, required=True)
    for name in ("rotate", "show"):
        p = sub.add_parser(name)
        p.add_argument("--run-object", type=Path, required=True)
        p.add_argument("--etcd-endpoints", required=True)
    p = sub.choices["rotate"]
    p.add_argument("--validator-url", action="append", default=[],
                   help="HTTPS endpoint of a CURRENT validator (repeat); default: the endpoint records in the store")
    p.add_argument("--tls-sha256", default="", help="certificate pin (hex) of the validator endpoints given")
    p.add_argument("--add", default="", help="<validator id>:<public key hex> of the validator to put in")
    p.add_argument("--remove", default="", help="validator id to take out")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--operator-seed-file", type=Path, default=None,
                   help="the operator's 32-byte key file (a key sealed in validator_quorum.rotation.operator_pubkeys); "
                        "needed for everything but --dry-run")
    args = ap.parse_args(argv)
    if args.cmd == "keygen":
        import os
        from nacl.signing import SigningKey
        if args.seed_file.exists():
            print(json.dumps({"ok": False, "refused": "the seed file exists"}))
            return 2
        sk = SigningKey.generate()
        fd = os.open(str(args.seed_file), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(bytes(sk))
        print(json.dumps({"ok": True, "pubkey_hex": bytes(sk.verify_key).hex()}))
        return 0
    ro = _load_run_object(args.run_object)
    store = EtcdControlStore([e for e in args.etcd_endpoints.split(",") if e], timeout=5.0)
    try:
        if args.cmd == "show":
            chain = Chain(ro)
            chain.extend_many(read_links(store, ro))
            cur = chain.current
            print(json.dumps({"seq": cur.seq, "threshold": cur.threshold, "effective_unix_ms": cur.effective_unix_ms,
                              "validators": {v: p.hex() for v, p in cur.validators},
                              "endpoints": {v: b["urls"] for v, b in read_endpoints(store, ro, cur).items()}},
                             indent=2, sort_keys=True))
            return 0
        add = None
        if args.add:
            vid, _, pub = args.add.partition(":")
            add = (vid, bytes.fromhex(pub))
        # the validators to ask: those given, plus every current member's own signed endpoint record
        default_pin = bytes.fromhex(args.tls_sha256) if args.tls_sha256 else None
        pins: dict[str, bytes | None] = {u: default_pin for u in args.validator_url}
        chain = Chain(ro)
        chain.extend_many(read_links(store, ro))
        for b in read_endpoints(store, ro, chain.current).values():
            if b["urls"].get("admission"):
                pins[b["urls"]["admission"]] = bytes(b["tls_sha256"]) or default_pin
        urls = list(pins)
        op_seed = args.operator_seed_file.read_bytes()[:32] if args.operator_seed_file is not None else None
        report = rotate(store, ro, urls, add=add, remove=args.remove or None, tls_sha256=pins, dry_run=args.dry_run,
                        operator_seed=op_seed)
    except DynError as exc:
        print(json.dumps({"ok": False, "refused": exc.status.name, "detail": str(exc)}))
        return 2
    print(json.dumps({"ok": True, **report}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
