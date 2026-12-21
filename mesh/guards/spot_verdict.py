"""Spot validation: which work is replayed, and the signed verdict of a replay.

WHICH WORK. A work unit is one ACCEPTED contribution of a committed UPDATE record: (fragment, the
record's version, node, incarnation, offer id). Whether it is replayed is decided after the record is
committed, from two things the learner does not have when it sends the offer:

  * the BEACON of the record: the home's signature over the whole committed record (`term_sig_hex` of the
    record proof, `mesh/runtime/backbone/trunk_auth.py`; with sealed `signed_terms` the validators' term
    grant that rides in the proof is mixed in). It exists only once the round is closed, covers every
    contributor and the round's time stamp, and is made with a key the run already seals
    (`legacy_trunk_home.home_pubkeys`): no new source of randomness is introduced;
  * the SAMPLE TAG: the spot validator's Ed25519 signature over (run, beacon, unit). The unit is replayed
    when the first 64 bits of SHA-256(tag) are below probability x 2^64.

The tag is published only inside a verdict that enters a record (a mismatch), so a learner cannot tell
which of its rounds were replayed; whoever holds a verdict verifies the tag with the sealed public key and
recomputes the decision, so the validator cannot have picked the unit by hand after seeing the offer
(a deterministic signature over fixed inputs has one value; see TRUST_SPOT.md for what a spot validator
that deviates from the signing rule could do, and why it is in the trusted set).

The probability is the sealed base rate times the largest multiplier that applies to the identity in the
round's own recorded ledger: still on the new-identity ramp, standing other than normal, or of a class
the admission record does not attest (a hook: no admission class exists in this tree yet).

THE VERDICT is a canonical JSON object without a float: the unit, the offer's content ids, the beacon,
the tag, the probability used, the backend that replayed, `result` ("match", "mismatch",
"could_not_replay" with a reason), the per-class statistic (`mesh/guards/spot_stats.py`), the thresholds
it was judged under, and the validator's signature over all of it. Its id is the first 16 hex characters
of the SHA-256 of the signed object. `verify_verdict` is everything a checker needs: the signature, the
tag, the sampling decision and the judgement are all recomputed from the verdict's own bytes and the
sealed policy.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from mesh.guards.spot_stats import PPM, SpotThresholds, judge, stats_are_well_formed

DOMAIN_SAMPLE = b"mesh.spot.sample.v1\x00"
DOMAIN_VERDICT = b"mesh.spot.verdict.v1\x00"
RESULTS = ("match", "mismatch", "could_not_replay")
BEACON_RECORD_SIG = "home_record_sig"
BEACON_RECORD_SIG_AND_GRANT = "home_record_sig+validator_term_grant"
BEACON_KINDS = (BEACON_RECORD_SIG, BEACON_RECORD_SIG_AND_GRANT)
VID_HEX = 16
# The admission record's attestation classes that count as attested (an internal lane,
# `mesh/control/attestation.py`: "measured-tpm", "enclave-key"; "software" and "none" do not).
ATTESTED_CLASSES = ("measured-tpm", "enclave-key")
_TWO64 = 1 << 64


class SpotVerdictError(ValueError):
    """A verdict that does not verify; `.reason` is one short token."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def _canon(doc: Mapping[str, Any]) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _no_floats(value: Any) -> bool:
    if isinstance(value, float):
        return False
    if isinstance(value, Mapping):
        return all(isinstance(k, str) and _no_floats(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(_no_floats(v) for v in value)
    return isinstance(value, (str, int, bool)) or value is None


# ---- the beacon -------------------------------------------------------------------------------------

def beacon_from_proof(proof: Mapping[str, Any] | None) -> tuple[str, str] | None:
    """(kind, beacon hex) of a committed record from its proof, or None when the proof carries no
    signature over the whole record (a record without one is not sampled: nothing unpredictable names it)."""
    if not isinstance(proof, Mapping):
        return None
    sig = str(proof.get("term_sig_hex") or "")
    if len(sig) != 128:
        return None
    try:
        raw = bytes.fromhex(sig)
    except ValueError:
        return None
    grant = str(proof.get("grant_b64") or "")
    h = hashlib.sha256(b"mesh.spot.beacon.v1\x00" + raw)
    if grant:
        h.update(b"\x00" + grant.encode("ascii", "replace"))
        return BEACON_RECORD_SIG_AND_GRANT, h.hexdigest()
    return BEACON_RECORD_SIG, h.hexdigest()


# ---- sampling ---------------------------------------------------------------------------------------

def unit_preimage(*, run_id: str, beacon: str, fragment_id: int, record_version: int, node_id: int,
                  incarnation: int, offer_id: str) -> bytes:
    return DOMAIN_SAMPLE + _canon({
        "run_id": str(run_id), "beacon": str(beacon), "fragment_id": int(fragment_id),
        "record_version": int(record_version), "node_id": int(node_id), "incarnation": int(incarnation),
        "offer_id": str(offer_id),
    })


def sample_tag(seed: bytes, preimage: bytes) -> str:
    return SigningKey(bytes(seed)).sign(preimage).signature.hex()


def tag_draw(tag_hex: str) -> int:
    """The 64-bit draw of a tag."""
    return int.from_bytes(hashlib.sha256(bytes.fromhex(tag_hex)).digest()[:8], "big")


def probability_ppm(rate_ppm: int, weight_ppm: int) -> int:
    return max(0, min(PPM, (int(rate_ppm) * int(weight_ppm)) // PPM))


def is_sampled(tag_hex: str, p_ppm: int) -> bool:
    return tag_draw(tag_hex) < (int(p_ppm) * _TWO64) // PPM


def sample_weight(sealed: Mapping[str, Any], *, ramp_rounds: int, action: str, attested: bool | None) -> tuple[int, list[str]]:
    """(the multiplier in ppm, the reasons that apply) for an identity in a round, from the sealed
    `update_guards` map and that round's ledger read. `attested` None: the run has no admission class."""
    merged_ramp = int(sealed.get("young_ramp_rounds", 10))
    reasons: list[str] = []
    weight = PPM
    if merged_ramp > 0 and int(ramp_rounds) < merged_ramp:
        reasons.append("young")
        weight = max(weight, int(sealed.get("spot_weight_young_ppm", PPM)))
    if str(action) != "normal":
        reasons.append("distrusted")
        weight = max(weight, int(sealed.get("spot_weight_distrusted_ppm", PPM)))
    if attested is False:
        reasons.append("unattested")
        weight = max(weight, int(sealed.get("spot_weight_unattested_ppm", PPM)))
    return weight, reasons


# ---- the verdict ------------------------------------------------------------------------------------

def build_verdict(
    *,
    seed: bytes,
    run_id: str,
    unit: Mapping[str, Any],
    beacon_kind: str,
    beacon: str,
    tag_hex: str,
    p_ppm: int,
    weight_reasons: Sequence[str],
    backend: str,
    result: str,
    reason: str = "",
    stats: Mapping[str, Mapping[str, int]] | None = None,
    thresholds: SpotThresholds | None = None,
    failed: Sequence[str] = (),
    offer_cids: Mapping[str, str] | None = None,
    replay_ms: int = 0,
    decided_unix_ms: int = 0,
    state_root: str = "",
    audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if result not in RESULTS:
        raise ValueError(f"unknown result {result!r}")
    pub = bytes(SigningKey(bytes(seed)).verify_key).hex()
    doc: dict[str, Any] = {
        "v": 1,
        "kind": "spot_verdict",
        "run_id": str(run_id),
        "fragment_id": int(unit["fragment_id"]),
        "record_version": int(unit["record_version"]),
        "base_version": int(unit["base_version"]),
        "node_id": int(unit["node_id"]),
        "incarnation": int(unit["incarnation"]),
        "offer_id": str(unit["offer_id"]),
        "c_steps": int(unit.get("c_steps", 0)),
        "c_tokens": int(unit.get("c_tokens", 0)),
        "grant_ids": [str(g) for g in (unit.get("grant_ids") or ())],
        "offer_cids": {str(k): str(v) for k, v in sorted((offer_cids or {}).items())},
        "state_root": str(state_root),
        "beacon_kind": str(beacon_kind),
        "beacon": str(beacon),
        "tag_hex": str(tag_hex),
        "p_ppm": int(p_ppm),
        "weight_reasons": sorted(str(r) for r in weight_reasons),
        "backend": str(backend),
        "result": str(result),
        "reason": str(reason),
        "stats": {str(c): {str(k): int(v) for k, v in sorted(st.items())} for c, st in sorted((stats or {}).items())},
        "thresholds": (thresholds.to_doc() if thresholds is not None else {}),
        "failed": sorted(str(f) for f in failed),
        "replay_ms": int(replay_ms),
        "decided_unix_ms": int(decided_unix_ms),
        "pubkey_hex": pub,
    }
    if audit is not None and audit.get("status") not in (None, "off"):
        # rule B of spot_audit: what the unit is (an audit window, a mismatch by rule, an ordinary window), the
        # marker and the beacon the selection was computed with. Absent on every verdict of a run that does
        # not seal the rule: such a verdict is byte for byte what it was.
        doc["audit"] = {str(k): ([int(x) for x in v] if isinstance(v, (list, tuple)) else (int(v) if isinstance(v, int) and not isinstance(v, bool) else str(v)))
                        for k, v in sorted(audit.items())}
    doc["sig_hex"] = SigningKey(bytes(seed)).sign(DOMAIN_VERDICT + _canon(doc)).signature.hex()
    return doc


def verdict_id(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canon(doc)).hexdigest()[:VID_HEX]


def verdict_bytes(doc: Mapping[str, Any]) -> bytes:
    return _canon(doc)


_INT_FIELDS = ("v", "fragment_id", "record_version", "base_version", "node_id", "incarnation", "c_steps", "c_tokens",
               "p_ppm", "replay_ms", "decided_unix_ms")
_STR_FIELDS = ("kind", "run_id", "offer_id", "beacon_kind", "beacon", "tag_hex", "backend", "result", "reason",
               "pubkey_hex", "sig_hex", "state_root")
_ALL_FIELDS = frozenset(_INT_FIELDS + _STR_FIELDS + ("grant_ids", "offer_cids", "weight_reasons", "stats", "thresholds", "failed"))


def verify_verdict(
    doc: Any,
    *,
    pubkeys: Sequence[str],
    run_id: str | None = None,
    sealed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify one verdict against the sealed spot validator keys; returns it. Raises `SpotVerdictError`.

    Checked: the shape (no float, no unknown field), the signer is a sealed key, the signature over the
    whole object, the sample tag (the same key's signature over run, beacon and unit), that the tag's draw
    is under the probability the verdict states, and that `result` and `failed` are what `judge` gives for
    the verdict's own numbers and thresholds. With `sealed` (the run's `update_guards` map): the
    thresholds are the sealed ones and the probability is at most the sealed base rate times the largest
    sealed multiplier. What the verdict CANNOT prove is in TRUST_SPOT.md (that the replay was honest: the
    spot validator is trusted for that, as a home is trusted to merge)."""
    if not isinstance(doc, Mapping) or (set(doc) != _ALL_FIELDS and set(doc) != _ALL_FIELDS | {"audit"}) or not _no_floats(doc):
        raise SpotVerdictError("spot_verdict_malformed", "fields")
    for k in _INT_FIELDS:
        if type(doc[k]) is not int:
            raise SpotVerdictError("spot_verdict_malformed", k)
    for k in _STR_FIELDS:
        if type(doc[k]) is not str:
            raise SpotVerdictError("spot_verdict_malformed", k)
    if doc["v"] != 1 or doc["kind"] != "spot_verdict" or doc["result"] not in RESULTS or doc["beacon_kind"] not in BEACON_KINDS:
        raise SpotVerdictError("spot_verdict_malformed", "kind")
    if run_id is not None and doc["run_id"] != str(run_id):
        raise SpotVerdictError("spot_verdict_other_run")
    pub_hex = doc["pubkey_hex"]
    if pub_hex not in {str(p) for p in pubkeys}:
        raise SpotVerdictError("spot_verdict_unknown_signer")
    body = {k: v for k, v in doc.items() if k != "sig_hex"}
    try:
        vk = VerifyKey(bytes.fromhex(pub_hex))
        vk.verify(DOMAIN_VERDICT + _canon(body), bytes.fromhex(doc["sig_hex"]))
    except (BadSignatureError, ValueError) as exc:
        raise SpotVerdictError("spot_verdict_bad_signature") from exc
    pre = unit_preimage(run_id=doc["run_id"], beacon=doc["beacon"], fragment_id=doc["fragment_id"],
                        record_version=doc["record_version"], node_id=doc["node_id"], incarnation=doc["incarnation"],
                        offer_id=doc["offer_id"])
    try:
        vk.verify(pre, bytes.fromhex(doc["tag_hex"]))
    except (BadSignatureError, ValueError) as exc:
        raise SpotVerdictError("spot_verdict_bad_sample_tag") from exc
    if not (0 < doc["p_ppm"] <= PPM) or not is_sampled(doc["tag_hex"], doc["p_ppm"]):
        raise SpotVerdictError("spot_verdict_unit_was_not_sampled")
    th_doc = doc["thresholds"]
    if not isinstance(th_doc, Mapping) or any(type(v) is not int for v in th_doc.values()):
        raise SpotVerdictError("spot_verdict_malformed", "thresholds")
    th = SpotThresholds.from_doc(th_doc)
    if doc["result"] == "could_not_replay":
        if doc["stats"] or doc["failed"] or not doc["reason"]:
            raise SpotVerdictError("spot_verdict_malformed", "could_not_replay carries a reason and no numbers")
    else:
        if not stats_are_well_formed(doc["stats"]):
            raise SpotVerdictError("spot_verdict_malformed", "stats")
        result, failed = judge(doc["stats"], th)
        if result != doc["result"] or sorted(failed) != list(doc["failed"]):
            raise SpotVerdictError("spot_verdict_judgement_differs", f"the numbers give {result} {failed}")
    if sealed is not None:
        from mesh.guards.spot_audit import thresholds_for       # exact for an offer citing an audit grant
        if th != thresholds_for(sealed, str(doc.get("run_id", "")), doc.get("grant_ids"), doc.get("audit")) and doc["result"] != "could_not_replay":
            raise SpotVerdictError("spot_verdict_thresholds_not_sealed")
        from mesh.guards.spot_audit import verify_audit_claim
        if "audit" in doc and not (isinstance(doc["audit"], Mapping) and verify_audit_claim(sealed, doc["run_id"], doc["node_id"], doc["audit"])):
            raise SpotVerdictError("spot_verdict_audit_claim_differs")
        top = max(int(sealed.get(k, PPM)) for k in ("spot_weight_young_ppm", "spot_weight_unattested_ppm", "spot_weight_distrusted_ppm"))
        if doc["p_ppm"] > probability_ppm(int(sealed.get("spot_sample_rate_ppm", 0)), max(PPM, top)):
            raise SpotVerdictError("spot_verdict_probability_above_sealed")
    return dict(doc)


# ---- the arithmetic of sampling ---------------------------------------------------------------------

def rounds_between_checks(*, trusted_machines: float, fleet_size: float, replay_cost_ratio: float = 1.0,
                          weight: float = 1.0) -> float:
    """A learner's rounds between two replays of its work, on average: N = 1/q with
    q = weight x trusted / (fleet x cost), where `replay_cost_ratio` is the trusted machine's time to
    replay one learner-round over the learner's own time for it (1.0: the same hardware and code)."""
    q = float(weight) * float(trusted_machines) / (float(fleet_size) * float(replay_cost_ratio))
    return float("inf") if q <= 0.0 else 1.0 / min(1.0, q)


def survival_probability(*, q: float, cheat_fraction: float, rounds: float, power: float = 1.0,
                         mismatches_to_quarantine: int = 1) -> float:
    """The probability that a learner cheating on a fraction f of its rounds has fewer than k mismatch
    verdicts after `rounds` rounds, each round replayed with probability q and a replayed cheat found with
    probability `power` (1 - the test's false-negative rate): the binomial tail below k with p = q f power."""
    p = max(0.0, min(1.0, float(q) * float(cheat_fraction) * float(power)))
    n = int(rounds)
    k = max(1, int(mismatches_to_quarantine))
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0 if n >= k else 1.0
    total = 0.0
    for j in range(min(k, n + 1)):
        log_term = (math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                    + j * math.log(p) + (n - j) * math.log1p(-p))
        total += math.exp(log_term)
    return min(1.0, total)


def honest_false_quarantine_probability(*, q: float, rounds: float, false_positive_rate: float,
                                        mismatches_to_quarantine: int = 1) -> float:
    """The probability that an honest learner collects k mismatch verdicts in `rounds` rounds."""
    return 1.0 - survival_probability(q=q, cheat_fraction=1.0, rounds=rounds, power=float(false_positive_rate),
                                      mismatches_to_quarantine=mismatches_to_quarantine)
