"""Independent pure-NumPy correctness oracle for the trunk merge, outer step,
publication, and router-averaging specification.

Deliberately imports ZERO code from ``mesh.runtime.trunk_syncer.merge``,
``outer``, ``publish``, ``router_avg``, ``install``, or ``syncer`` so that a
deterministic bug in the trunk-home engine CANNOT hide behind a shared
implementation.

What this oracle verifies from first principles:
  1. Home Ed25519 signatures on every ``VersionRecord`` proof against the
     sealed ``home_pubkeys`` in ``RunObject['legacy_trunk_home']``.
  2. Agreement between learners' signed receipts (the home-signed proofs and
     accepted contributor lists learners observed) and the durable records
     collected from relays.
  3. Cross-check of every accepted contributor's metadata (``node_id``,
     ``incarnation``, ``fragment_id``, ``version``, ``c_steps``, ``c_tokens``,
     computed contributor weight) against the learner's own submission log
     (never trusting home-reported cohort metadata blindly).
  4. Independent pure-NumPy replay of the full trunk algorithm from genesis
     ``pub_XXX.bf16`` using ONLY the sealed ``legacy_trunk_home`` policy and
     reconstructed learner packets:
       - CSRC packet dequantization & sorted-node-id fp32 reduction
       - RDA / AVG merge with independent weight, norm, consensus, cap & mass
       - Coupled outer momentum with alignment gating, negative-cos decay,
         per-density-stage ``r0`` tracking, excess-debt damping, momentum cap,
         debt-offer cap, and quadratic combined-stale cap
       - Dense HQ4 publication quantization, bf16 RNE install, publication
         residual carry, and canonical per-key SHA-256 fragment digest
       - ``router_avg`` equal-weight fp32 mean and fp32/bf16 digest
  5. Learner install-journal convergence and full per-fragment accounting for
     ALL fragments (never silently skipping 0-version fragments).
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import struct
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from nacl.exceptions import BadSignatureError
from nacl.signing import VerifyKey

from mesh.participant.backends.synthetic.layout import (
    SyntheticFragmentLayout,
    _f32_to_bf16_bytes,
    fragment_digest_from_raw_bytes,
    load_layouts_from_genesis,
)
from mesh.participant.backends.synthetic.payloads import (
    ROUTER_AVG_FAMILY,
    ROUTER_AVG_MAGIC,
    build_trunk_offer,
    verify_expert_fold_payload,
)
from mesh.runtime.backbone import csrda_wire as _wire

_CLS_RDA = "rda"
_CLS_AVG = "avg"
_KIND_UPDATE = "UPDATE"
_ACCEPTED = "accepted"
_CONS_EPS = 1e-12
_HQ4_QMAX = 7.0
_HQ4_SCALE_FLOOR = 1e-12
_F32_TINY = float(np.finfo(np.float32).tiny)


@dataclass
class OracleDivergence:
    kind: str
    fragment_id: int
    version: int
    expected: str
    actual: str
    offer_id: str = ""
    node_id: int = 0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "fragment_id": self.fragment_id,
            "version": self.version,
            "expected": self.expected,
            "actual": self.actual,
            "offer_id": self.offer_id,
            "node_id": self.node_id,
            "detail": self.detail,
        }


@dataclass
class IndependentOracleReport:
    exact: bool
    fragments_total: int
    fragments_advancing: int
    fragments_zero_version: list[int]
    replay_verified_fragments: int
    versions_checked: int
    updates_checked: int
    noops_checked: int
    accepted_offers_checked: int
    fault_offers_submitted: int
    fault_offers_accepted: int
    home_proofs_verified: int
    learner_receipts_checked: int
    learner_installs_checked: int
    expert_folds_checked: int
    per_fragment: dict[int, dict[str, Any]] = field(default_factory=dict)
    first_divergence: OracleDivergence | None = None
    divergences: list[OracleDivergence] = field(default_factory=list)
    # sealed guards: what the checker took from the record because the state behind it is not in the
    # offers or the record chain (counts by kind), and how many passes it replayed
    guard_notes: dict[str, int] = field(default_factory=dict)
    acknowledged_offers_checked: int = 0
    # records whose second home signature (the term and the whole record by hash) this checker verified
    home_record_signatures_verified: int = 0
    # records whose proof carries that signature and it did NOT verify against the record as this checker holds it,
    # while the signature was not required and the served form was not given (see verify_fleet_independent)
    home_record_signatures_not_verified: int = 0
    # accepted offers whose learner signature this checker verified, and how many of them bind the scalars
    learner_signatures_verified: int = 0
    learner_signatures_binding_scalars: int = 0
    # sealed guards: recorded refusals this checker could not verify, per identity (how many the home's
    # reputation rule counts, how many it does not, the share of the identity's rows), and the limits used
    unverified_refusals: dict[str, Any] = field(default_factory=dict)
    # sealed halt_resume_pubkey: halt records that stopped a fragment, and resume records whose operator
    # signature this checker verified (both are reported only for a run that seals the key or shows a mark)
    halt_resume_sealed: bool = False
    halt_stops_checked: int = 0
    halt_resumes_verified: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            **({"halt_stops_checked": self.halt_stops_checked, "halt_resumes_verified": self.halt_resumes_verified}
               if (self.halt_resume_sealed or self.halt_stops_checked or self.halt_resumes_verified) else {}),
            "exact": self.exact,
            "fragments_checked": self.fragments_total,
            "fragments_total": self.fragments_total,
            "fragments_advancing": self.fragments_advancing,
            "fragments_zero_version": list(self.fragments_zero_version),
            "replay_verified_fragments": self.replay_verified_fragments,
            "versions_checked": self.versions_checked,
            "updates_checked": self.updates_checked,
            "noops_checked": self.noops_checked,
            "accepted_offers_checked": self.accepted_offers_checked,
            "fault_offers_submitted": self.fault_offers_submitted,
            "fault_offers_accepted": self.fault_offers_accepted,
            "home_proofs_verified": self.home_proofs_verified,
            "home_record_signatures_verified": self.home_record_signatures_verified,
            "home_record_signatures_not_verified": self.home_record_signatures_not_verified,
            "learner_signatures_verified": self.learner_signatures_verified,
            "learner_signatures_binding_scalars": self.learner_signatures_binding_scalars,
            "learner_receipts_checked": self.learner_receipts_checked,
            "learner_installs_checked": self.learner_installs_checked,
            "expert_folds_checked": self.expert_folds_checked,
            "per_fragment": {str(k): v for k, v in sorted(self.per_fragment.items())},
            "guard_notes": dict(self.guard_notes),
            "unverified_refusals": dict(self.unverified_refusals),
            "acknowledged_offers_checked": self.acknowledged_offers_checked,
            "first_divergence": self.first_divergence.to_dict() if self.first_divergence else None,
            "divergence_count": len(self.divergences),
        }


@dataclass(frozen=True)
class IndependentPolicy:
    """Trunk merge/outer/publish parameters read strictly from sealed policy."""

    memory_mode: str = "candidate"
    outer_lr: float = 0.7
    density_schedule: str = "0:0.125"
    sensitive_density: float = 0.125
    debt_lane: bool = True
    debt_density_ratio: float = 0.25
    rda_amp: str = "1.5:1.5@64"
    rda_cap_ref: str = "qbar"
    merge_rule: str = "rda"
    excess_debt_damping: str = "auto"
    min_cohort: int = 3
    rms_clip: float = float("inf")
    radial_target: str = "sent"
    weight_quality_exp: float = 0.0
    learner_weight: float = 1.0
    r0_warmup_versions: int = 16
    r0_track_alpha: float = 0.1
    H: int = 24
    block_size: int = 4096
    value_bits: int = 4
    ramp_boundaries: int = 64
    momentum_start: float = 0.2
    momentum_end: float = 0.7
    momentum_alignment_floor: float = 0.0
    momentum_alignment_full: float = 0.5
    momentum_cap_start: float = 0.25
    momentum_cap_end: float = 0.75
    debt_offer_cap_start: float = 0.25
    debt_offer_cap_end: float = 0.5
    combined_stale_cap_start: float = 0.5
    combined_stale_cap_end: float = 1.0
    negative_momentum_decay: float = 0.25
    sensitive_momentum_scale: float = 0.5
    dd_plain_momentum: float = 0.9
    publication_residual: bool = True
    outer_momentum_rule: str = "gated"
    outer_arithmetic: int = 0
    # (max rms, max abs, max cumulative rms, window) when the run seals its aggregate bounds, else None
    aggregate_bounds: Any = None

    @classmethod
    def from_sealed_policy(cls, lth: Mapping[str, Any] | None) -> "IndependentPolicy":
        if not lth:
            return cls()
        return cls(
            memory_mode=str(lth.get("memory", "candidate")),
            outer_lr=float(lth.get("outer_lr", 0.7)),
            density_schedule=str(lth.get("density_schedule", "0:0.125")),
            sensitive_density=float(lth.get("sensitive_density", 0.125)),
            debt_lane=bool(lth.get("debt_lane", True)),
            debt_density_ratio=float(lth.get("debt_density_ratio", 0.25)),
            rda_amp=str(lth.get("rda_amp", "1.5:1.5@64")),
            rda_cap_ref=str(lth.get("rda_cap_ref", "qbar")),
            merge_rule=str(lth.get("merge_rule", "rda")),
            excess_debt_damping=str(lth.get("excess_debt_damping", "auto")),
            min_cohort=int(lth.get("min_cohort", 3)),
            radial_target=str(lth.get("radial_target", "sent")),
            weight_quality_exp=float(lth.get("weight_quality_exp", 0.0)),
            r0_track_alpha=float(lth.get("r0_track_alpha", 0.1)),
            H=int(lth.get("H", 24)),
            publication_residual=bool(lth.get("publication_residual", True)),
            outer_momentum_rule=str(lth.get("outer_momentum_rule", "gated")),
            outer_arithmetic=int(lth.get("outer_arithmetic", 0) or 0),
            aggregate_bounds=sealed_aggregate_bounds_of(lth),
        )

    def effective_radial_target(self) -> str:
        if self.radial_target == "auto":
            return "raw" if self.memory_mode in ("control", "ef_only") else "sent"
        return self.radial_target

    def damping_enabled(self) -> bool:
        flag = self.excess_debt_damping.lower()
        if flag in ("1", "on", "true", "yes"):
            return True
        if flag in ("0", "off", "false", "no"):
            return False
        return self.memory_mode == "candidate"

    def rda_amp_at(self, version: int) -> float:
        ramp, _, versions_s = self.rda_amp.partition("@")
        start_s, _, end_s = ramp.partition(":")
        start = float(start_s)
        end = float(end_s) if end_s else start
        versions = int(versions_s) if versions_s else 1
        if versions <= 1:
            return end
        prog = min(1.0, max(0.0, (int(version) - 1) / float(versions - 1)))
        return start + (end - start) * prog

    def density_at_step(self, step: int) -> float:
        items = []
        for part in self.density_schedule.split(","):
            part = part.strip()
            if not part:
                continue
            s_str, d_str = part.split(":")
            items.append((int(s_str), float(d_str)))
        items.sort()
        val = items[0][1]
        for s_start, d_val in items:
            if int(step) >= s_start:
                val = d_val
        return float(val)


# ---------------------------------------------------------------------------
# Pure-NumPy primitives (independent of torch and trunk_syncer)
# ---------------------------------------------------------------------------

def _cid_of(payload: bytes) -> str:
    return "b2:" + hashlib.blake2b(bytes(payload), digest_size=32).hexdigest()


def _bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).copy()


def _f32_round_bf16_f32(arr: np.ndarray) -> tuple[np.ndarray, bytes]:
    raw = _f32_to_bf16_bytes(arr)
    return _bf16_bytes_to_f32(raw), raw


def _f64_norm(arr: np.ndarray) -> float:
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 0.0
    # A fixed-order sum (NumPy's pairwise order), as the home's norms are: a BLAS dot product gives other
    # last bits on another processor type, vector width or thread count.
    return float(math.sqrt(float(np.sum(np.square(x), dtype=np.float64))))


def _f64_dot(a: np.ndarray, b: np.ndarray) -> float:
    xa = np.asarray(a, dtype=np.float64).reshape(-1)
    xb = np.asarray(b, dtype=np.float64).reshape(-1)
    if xa.size == 0:
        return 0.0
    return float(np.sum(xa * xb, dtype=np.float64))   # fixed order, as the home's


def _fixed_gram(mat: np.ndarray) -> np.ndarray:
    """mat times its transpose in double precision, each entry a fixed-order sum over the columns (the
    guards compute it so: no BLAS product)."""
    m64 = np.ascontiguousarray(mat, dtype=np.float64)
    out = np.empty((m64.shape[0], m64.shape[0]), dtype=np.float64)
    for i in range(m64.shape[0]):
        out[i] = np.sum(m64[i][None, :] * m64, axis=1, dtype=np.float64)
    return out


def _fixed_weighted_rows(w: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """The weighted sum of the rows in double precision, the rows added one after the other."""
    m64 = np.ascontiguousarray(mat, dtype=np.float64)
    acc = np.zeros(m64.shape[1], dtype=np.float64)
    for i in range(m64.shape[0]):
        acc += np.float64(w[i]) * m64[i]
    return acc


def _lin_ramp(start: float, end: float, progress: float) -> float:
    p = min(1.0, max(0.0, float(progress)))
    return float(start) + (float(end) - float(start)) * p


def _spec_contributor_weight(c_tokens: int, c_steps: int, role_weight: float, quality_exp: float) -> float:
    tok = float(int(c_tokens))
    steps = float(int(c_steps))
    return tok * ((tok / steps) ** float(quality_exp)) * float(role_weight)


def _verify_home_record_proof(
    *,
    run_id: str,
    run_epoch: int,
    fragment_id: int,
    version: int,
    prev_digest: str,
    digest: str,
    blob_cid: str,
    kind: str,
    proof: Mapping[str, Any],
    home_pubkeys: Mapping[str, bytes],
) -> tuple[bool, str]:
    holder = str(proof.get("holder_id", ""))
    expected_pub = home_pubkeys.get(holder)
    if expected_pub is None:
        return False, f"unknown home holder_id={holder!r}"
    if str(proof.get("pubkey_hex", "")) != expected_pub.hex():
        return False, f"home pubkey mismatch for holder_id={holder!r}"
    msg = b"mesh-trunk-record-v1\0" + json.dumps(
        {
            "run_id": str(run_id),
            "run_epoch": int(run_epoch),
            "fragment_id": int(fragment_id),
            "version": int(version),
            "prev_digest": str(prev_digest),
            "digest": str(digest),
            "blob_cid": str(blob_cid),
            "kind": str(kind),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    try:
        sig = bytes.fromhex(str(proof.get("sig_hex", "")))
        VerifyKey(expected_pub).verify(msg, sig)
        return True, ""
    except (ValueError, BadSignatureError) as exc:
        return False, f"invalid home Ed25519 signature: {exc}"


def _halt_resume_signature_refusal(operator_pubkey: bytes, stats: Mapping[str, Any], *, run_id: str, run_epoch: int,
                                   fragment_id: int, halt_version: int, halt_digest: str) -> str:
    """"" when a resume record's statistics carry the operator's Ed25519 signature over the resume statement
    for exactly this halt, else why not. This checker's own reading of the rule: the signature is sixteen
    statistics ``halt.resume.sig.00`` .. ``.15``, each one unsigned 32 bit big endian word of the 64 bytes;
    the signed bytes are the tag ``mesh-trunk-halt-resume-v1`` and a zero byte, then the JSON object of
    schema, run_id, run_epoch, fragment_id, halt_version, halt_digest with sorted keys and no spaces."""
    words = []
    for i in range(16):
        raw = stats.get(f"halt.resume.sig.{i:02d}")
        if raw is None:
            return f"the record carries no operator signature (statistic halt.resume.sig.{i:02d} is absent)"
        val = float(raw)
        if val != int(val) or not 0 <= int(val) <= 0xFFFFFFFF:
            return f"statistic halt.resume.sig.{i:02d} is not a 32 bit whole number"
        words.append(int(val))
    sig = struct.pack(">16I", *words)
    msg = b"mesh-trunk-halt-resume-v1\0" + json.dumps(
        {"schema": "mesh-trunk-halt-resume-v1", "run_id": str(run_id), "run_epoch": int(run_epoch),
         "fragment_id": int(fragment_id), "halt_version": int(halt_version), "halt_digest": str(halt_digest)},
        sort_keys=True, separators=(",", ":")).encode("utf-8")
    try:
        VerifyKey(bytes(operator_pubkey)).verify(msg, sig)
    except (BadSignatureError, ValueError) as exc:
        return f"the signature is not the sealed operator key's for this halt ({exc})"
    return ""


def _verify_learner_offer_signature(*, run_id: str, fragment_id: int, offer_id: str, kept: Mapping[str, Any]) -> tuple[bool, str]:
    """The LEARNER's signature on a retained offer, checked from the offer as the relays hold it.

    `kept["auth"]` is the node-auth header a relay stored beside the envelope (public key, time, signature,
    which scalars are bound); `kept["envelope"]` the envelope's fields; `kept["lanes"]` the packets. The
    identity is the key: the node id is derived from the public key (31 bits of BLAKE2b over the hex of
    SHA-256 of the key), so no admission record is needed to know WHOSE offer this is. The signature covers
    run, fragment, base version, node, incarnation, offer id, the hash of every packet, and (binding 1) the
    token and step counts, every lane's norms and the grant ids, and (binding 2) the envelope's control
    fields. This checker's own reading of the rule; none of the signer's code is used.

    What it does NOT show: that the key was admitted to the run when the offer arrived (the home checked
    that against a live session; it is in no record)."""
    auth = kept.get("auth")
    env = kept.get("envelope")
    if not isinstance(auth, Mapping) or not isinstance(env, Mapping):
        return False, "no node-auth header or envelope retained with the offer"
    try:
        pub = bytes.fromhex(str(auth.get("pubkey_hex", "")))
        if len(pub) != 32:
            return False, "public key is not 32 bytes"
        pid = hashlib.sha256(pub).hexdigest()
        node_of_key = int.from_bytes(hashlib.blake2b(pid.encode("utf-8"), digest_size=4).digest(), "big") & 0x7FFFFFFF
        node_id = int(env["node_id"])
        if node_of_key != node_id or int(auth.get("node_id", node_id)) != node_id or int(kept.get("node_id", node_id)) != node_id:
            return False, f"the key names node {node_of_key}, the offer says {node_id}"
        if str(env.get("offer_id", offer_id)) != str(offer_id) or int(env["fragment_id"]) != int(fragment_id):
            return False, "the retained envelope is another offer's"

        def f64(val: Any) -> str:
            f = float(val)
            if not math.isfinite(f):
                raise ValueError("non-finite scalar")
            return struct.pack(">d", 0.0 if f == 0.0 else f).hex()

        scalars = None
        if auth.get("scalars_bound", False):
            binding = 2 if (type(auth.get("scalars_binding")) is int and auth.get("scalars_binding") == 2) else 1
            lanes_kept = kept.get("lanes") or {}
            doc: dict[str, Any] = {
                "c_steps": int(kept.get("c_steps", env.get("c_steps", 0))), "c_tokens": int(kept.get("c_tokens", env.get("c_tokens", 0))),
                # the lane norms THIS checker folds (the retained offer's), not a second copy beside them
                "lanes": sorted(([str(c), f64(ln.get("g_norm", 0.0)), f64(ln.get("e_norm", 0.0))] for c, ln in lanes_kept.items()), key=lambda it: it[0]),
            }
            gids = kept.get("grant_ids") or env.get("grant_ids")
            if gids:
                doc["grant_ids"] = [str(g) for g in gids]
            if binding >= 2:
                doc["control"] = {
                    "run_epoch": int(env.get("run_epoch", 0) or 0), "term": int(env.get("term", 0) or 0),
                    "base_digest": str(env.get("base_digest", "") or ""),
                    "fragment_generation": int(env.get("fragment_generation", 0) or 0),
                    "density": f64(env.get("density", 0.0) or 0.0),
                    "density_epoch": int(-1 if env.get("density_epoch") is None else env["density_epoch"]),
                    "step_s": f64(env.get("step_s", 0.0) or 0.0),
                    "nominal_tokens_per_step": int(env.get("nominal_tokens_per_step", 0) or 0),
                    "nominal_sequence": int(env.get("nominal_sequence", 0) or 0),
                    "pacing": [f64(v) for v in (env.get("pacing") or ())],
                }
            scalars = hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        sig = bytes.fromhex(str(auth.get("sig_hex", "")))
        packets = []
        for cls_name, ln in (kept.get("lanes") or {}).items():
            packets.append((str(cls_name), "fresh", bytes(ln.get("fresh") or b"")))
            if ln.get("debt"):
                packets.append((str(cls_name), "debt", bytes(ln["debt"])))
        h = hashlib.sha256()
        for c, k, data in sorted(packets, key=lambda it: (it[0], it[1])):
            h.update(c.encode("utf-8") + b"\0" + k.encode("utf-8") + b"\0" + hashlib.sha256(data).digest())
        body: dict[str, Any] = {
            "run_id": str(run_id), "fragment_id": int(fragment_id), "version": int(env["version"]), "node_id": node_id,
            "incarnation": int(env["incarnation"]), "offer_id": str(offer_id), "packets_sha256": h.hexdigest(),
            "ts_ms": int(auth["ts_ms"]),
        }
        if auth.get("participant_incarnation") is not None:
            body["participant_incarnation"] = int(auth["participant_incarnation"])
        if scalars is not None:
            body["scalars_sha256"] = scalars
        msg = b"mesh-trunk-submit-v1\0" + json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        VerifyKey(pub).verify(msg, sig)
        return True, ("scalars_bound" if scalars is not None else "packets_only")
    except (KeyError, TypeError, ValueError, BadSignatureError) as exc:
        return False, f"invalid learner signature: {type(exc).__name__}: {exc}"


def _sealed_home_map_digest(sealed_policy: Mapping[str, Any] | None, run_epoch: int) -> str | None:
    """A record as a relay serves it names the sealed home map by digest (`home_map_digest`): SHA-256 of
    the JSON of schema 1, the run epoch and the map fragment -> home (fragments in numeric order). A record
    object rebuilt in another process does not carry that field, so the hash the home signed cannot be
    formed from it. For a run that seals the map as `fragment=home` pairs this is the digest, from the
    sealed policy alone; None when the policy seals no such map (then the collector must hand over the
    fields a served record carries: `served_record_fields`)."""
    raw = str((sealed_policy or {}).get("home_map") or "").strip()
    if not raw:
        return None
    try:
        homes = {int(k.strip()): v.strip() for k, v in (item.split("=", 1) for item in raw.split(",") if item.strip())}
    except ValueError:
        return None
    body = {"schema": 1, "run_epoch": int(run_epoch), "homes": homes}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _verify_home_whole_record_proof(
    *,
    run_id: str,
    record: Mapping[str, Any],
    proof: Mapping[str, Any],
    home_pubkeys: Mapping[str, bytes],
) -> tuple[bool, str]:
    """The home's SECOND signature: the term by name and every field of the record by hash.

    The first signature covers run, run epoch, fragment, version, the two digests, the blob id and the kind.
    It leaves out the term, the reason, the contributors (with every weight, lane norm and guard pin this
    checker judges) and the statistics (with the cohort evidence): a relay could change any of those and a
    checker reading only the first signature would then blame the home for the relay's change, or accept a
    record the home never wrote. This is this checker's own reading of the rule (canonical JSON: sorted
    keys, no whitespace, ASCII, no NaN; SHA-256 of it; domain `mesh-trunk-record-v2`), not the home's code."""
    holder = str(proof.get("holder_id", ""))
    expected_pub = home_pubkeys.get(holder)
    if expected_pub is None:
        return False, f"unknown home holder_id={holder!r}"
    if str(proof.get("pubkey_hex", "")) != expected_pub.hex():
        return False, f"home pubkey mismatch for holder_id={holder!r}"
    try:
        if isinstance(proof.get("term"), bool) or int(proof["term"]) != int(record["term"]):
            return False, f"signed for term {proof.get('term')!r}, the record says {record.get('term')!r}"
        plain = json.loads(json.dumps(dict(record)))
        rec_hash = hashlib.sha256(json.dumps(
            plain, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True).encode("utf-8")).hexdigest()
        msg = b"mesh-trunk-record-v2\0" + json.dumps(
            {
                "run_id": str(run_id),
                "run_epoch": int(record["run_epoch"]),
                "term": int(record["term"]),
                "fragment_id": int(record["fragment_id"]),
                "version": int(record["version"]),
                "prev_digest": str(record["prev_digest"]),
                "digest": str(record["digest"]),
                "blob_cid": str(record.get("blob_cid", "")),
                "kind": str(record["kind"]),
                "record_sha256": rec_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        VerifyKey(expected_pub).verify(msg, bytes.fromhex(str(proof.get("term_sig_hex", ""))))
        return True, ""
    except (KeyError, TypeError, ValueError, BadSignatureError) as exc:
        return False, f"invalid whole-record signature: {type(exc).__name__}: {exc}"


def _decode_csrc_to_sparse_coords(
    raw: bytes,
    layout: SyntheticFragmentLayout,
    cls_name: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Decode one CSRC frame into ``(flat_indices, fp32_values, encoded_density)``."""
    contrib = _wire.decode_contribution(bytes(raw))
    c_keys = layout.keys_for_class(cls_name)
    if len(contrib.keys) != len(c_keys):
        raise ValueError(f"CSRC key count {len(contrib.keys)} != layout {len(c_keys)} for cls={cls_name}")
    bs = int(contrib.block_size)
    idx_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    dens_num = 0
    dens_den = 0
    for ks, ck in zip(c_keys, contrib.keys):
        pkt = ck.fresh
        if pkt is None:
            continue
        n_blocks = int(ck.n_blocks)
        vals_i8 = np.asarray(pkt.values, dtype=np.int8)
        scales = np.asarray(pkt.scales, dtype=np.float32)
        if not pkt.sparse:
            deq = (vals_i8.astype(np.float32) * scales[:, None]).reshape(-1)[: ks.numel]
            pos = np.arange(ks.numel, dtype=np.int64) + int(ks.offset)
            # every entry, explicit zeros too: the home's norm of a packet is the fixed-order sum over
            # every decoded entry, and leaving the zeros out moves the pairwise blocks (other last bits)
            if deq.size:
                idx_parts.append(pos)
                val_parts.append(deq)
            dens_num += int(ks.numel)
            dens_den += int(ks.numel)
        else:
            local_idx = np.asarray(pkt.indices, dtype=np.int64)
            deq = vals_i8.astype(np.float32) * scales[:, None]
            block_bases = (np.arange(n_blocks, dtype=np.int64) * bs)[:, None]
            key_pos = (block_bases + local_idx).reshape(-1)
            flat_deq = deq.reshape(-1)
            in_range = key_pos < ks.numel       # padding out; explicit zeros stay (see above)
            if np.any(in_range):
                idx_parts.append(key_pos[in_range] + int(ks.offset))
                val_parts.append(flat_deq[in_range])
            dens_num += int(pkt.k)
            dens_den += bs
    if idx_parts:
        all_idx = np.concatenate(idx_parts)
        all_val = np.concatenate(val_parts).astype(np.float32, copy=False)
    else:
        all_idx = np.zeros(0, dtype=np.int64)
        all_val = np.zeros(0, dtype=np.float32)
    enc_density = float(dens_num) / float(max(1, dens_den))
    return all_idx, all_val, enc_density


def _decode_router_snapshot_raw(blob: bytes) -> tuple[dict[str, Any], np.ndarray]:
    if not blob.startswith(ROUTER_AVG_MAGIC) or len(blob) < len(ROUTER_AVG_MAGIC) + 4:
        raise ValueError("invalid router snapshot magic")
    size = struct.unpack_from("<I", blob, len(ROUTER_AVG_MAGIC))[0]
    start = len(ROUTER_AVG_MAGIC) + 4
    meta = json.loads(blob[start : start + size].decode("utf-8"))
    raw = blob[start + size :]
    keys = list(meta.get("keys") or ())
    is_fp32 = any(str(k).endswith("router.qb_beta") or str(k).startswith("qb_beta.") for k in keys)
    if is_fp32:
        vals = np.frombuffer(raw, dtype=np.float32).copy()
    else:
        vals = _bf16_bytes_to_f32(raw)
    if vals.size != int(meta["numel"]):
        raise ValueError("router snapshot length mismatch")
    return meta, vals


def _independent_hq4_quantize_dequantize(
    values: np.ndarray,
    layout: SyntheticFragmentLayout,
    block_size: int,
) -> np.ndarray:
    """Independent dense HQ4 block-absmax quantizer + dequantizer matching CSRR spec."""
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    out = np.zeros_like(flat, dtype=np.float32)
    bs = int(block_size)
    for ks in layout.keys:
        seg = flat[ks.offset : ks.offset + ks.numel]
        n = int(ks.numel)
        n_blocks = (n + bs - 1) // bs
        padded = np.zeros(n_blocks * bs, dtype=np.float32)
        padded[:n] = seg
        blocks = padded.reshape(n_blocks, bs)
        absmax = np.abs(blocks).max(axis=1)
        scales = np.maximum(absmax / np.float32(_HQ4_QMAX), np.float32(_HQ4_SCALE_FLOOR)).astype(np.float32)
        q = np.clip(np.round(blocks / scales[:, None]), -_HQ4_QMAX, _HQ4_QMAX).astype(np.int8)
        deq = (q.astype(np.float32) * scales[:, None]).reshape(-1)[:n]
        out[ks.offset : ks.offset + n] = deq
    return out


def _independent_max_debt_scale(m: np.ndarray, dd: np.ndarray, cap: float, fixed_order: bool = False) -> float:
    """Solve largest lambda in [0, 1] such that ||m + lambda * dd||_2 <= cap.

    `fixed_order` (sealed legacy_trunk_home.outer_arithmetic = 1): the rule the home follows then, restated
    here: the three sums in fixed-order double precision, the cap and the result rounded to single
    precision once. Otherwise this checker's earlier arithmetic."""
    mf = np.asarray(m, dtype=np.float32).reshape(-1)
    df = np.asarray(dd, dtype=np.float32).reshape(-1)
    if fixed_order:
        cap32 = max(0.0, float(np.float32(cap)))
        a, b, mm = _f64_dot(df, df), _f64_dot(mf, df), _f64_dot(mf, mf)
        if math.sqrt(max(0.0, mm + 2.0 * b + a)) <= cap32:
            return 1.0
        if math.sqrt(mm) > cap32:
            return 0.0
        if a <= _F32_TINY:
            return 1.0
        root = (-b + math.sqrt(max(0.0, b * b - a * (mm - cap32 * cap32)))) / a
        return float(np.float32(min(1.0, max(0.0, root))))
    cap = max(0.0, float(cap))
    full = _f64_norm((mf + df).astype(np.float64))
    if full <= cap:
        return 1.0
    m_norm = _f64_norm(mf)
    if m_norm > cap:
        return 0.0
    a = _f64_dot(df, df)
    if a <= _F32_TINY:
        return 1.0
    b = _f64_dot(mf, df)
    c = _f64_dot(mf, mf) - cap * cap
    disc = max(0.0, b * b - a * c)
    root = (-b + math.sqrt(disc)) / a
    return max(0.0, min(1.0, float(root)))


@dataclass
class _StageTracker:
    r0: float = 0.0
    count: int = 0
    frozen: bool = False

    def observe(self, rho: float, warmup: int, track_alpha: float) -> None:
        if not math.isfinite(rho):
            return
        if self.frozen:
            if track_alpha > 0.0:
                self.r0 = self.r0 + float(track_alpha) * (float(rho) - self.r0)
            return
        self.count += 1
        self.r0 = self.r0 + (float(rho) - self.r0) / float(self.count)
        if self.count >= int(warmup):
            self.frozen = True


@dataclass
class _ClassState:
    u: np.ndarray
    stages: dict[str, _StageTracker] = field(default_factory=dict)
    versions: int = 0

    def frozen_r0(self, density: float) -> float | None:
        key = f"{float(density):.6g}"
        st = self.stages.get(key)
        if st is None or not st.frozen:
            return None
        return float(st.r0)

    def observe_rho(self, rho: float, density: float, warmup: int, track_alpha: float) -> None:
        key = f"{float(density):.6g}"
        st = self.stages.get(key)
        if st is None:
            st = _StageTracker()
            self.stages[key] = st
        st.observe(rho, warmup, track_alpha)


def publication_mode_divergence(sealed: Mapping[str, Any] | None, stats: Any) -> str:
    """"" when the publication mode a regular fragment's UPDATE record names is the one the run SEALED
    (`legacy_trunk_home.publication_additive`, `publication_grid`, `publication_direct` with its
    fallback, `exact_publication`); else what differs. The mode decides what a version publishes and
    what stays in the home's remainder, so it is the sealed run object's to say, never the record's:
    a record that names a mode the run did not seal, or other parameters, or that omits the sealed
    additive mode, is a divergence. (The parameters are compared as the sealed map states them; the
    arithmetic of each mode is this checker's own.)"""
    lth = sealed if isinstance(sealed, Mapping) else {}
    st = stats if isinstance(stats, Mapping) else {}

    def flag(key: str) -> bool:
        return float(st.get(key, 0.0) or 0.0) == 1.0

    def same(prefix: str, want: Mapping[str, Any]) -> str:
        got = {k: st.get(f"pub.{k}") for k in want}
        bad = sorted(k for k in want if got[k] is None or float(got[k]) != float(want[k]))
        extra = sorted(k[4:] for k in st if k.startswith(f"pub.{prefix}_") and k[4:] not in want and k[4:] not in _PUBLICATION_MEASURED_STATS)
        if bad or extra:
            return (f"sealed {json.dumps({k: float(v) for k, v in sorted(want.items())})}, the record says "
                    f"{json.dumps({k: (None if got.get(k) is None else float(got[k])) for k in sorted(want)})}"
                    + (f" and also names {extra}" if extra else ""))
        return ""

    sealed_add, sealed_grid = lth.get("publication_additive"), lth.get("publication_grid")
    if flag("pub.xadd") or sealed_add is not None:
        if sealed_add is None:
            return "the record names the additive publication, which this run did not seal"
        if not flag("pub.xadd"):
            return "this run sealed the additive publication and the record does not name it"
        from mesh.runtime.trunk_syncer import pub_additive as _pa   # the sealed map's schema only
        return same("xadd", _pa.validate_sealed(sealed_add).stats())
    if flag("pub.xgrid") or sealed_grid is not None:
        if sealed_grid is None:
            return "the record names a publication grid, which this run did not seal"
        if not flag("pub.xgrid"):
            # with the grid sealed a version may still be the standard blob only through the sealed fallback
            return "" if (lth.get("publication_direct_fallback") is True and flag("pub.xfallback")) else \
                "this run sealed a publication grid and the record does not name it"
        from mesh.runtime.trunk_syncer import pub_grid as _pg       # the sealed map's schema only
        return same("xgrid", _pg.validate_sealed(sealed_grid).stats())
    if flag("pub.xdirect") and lth.get("publication_direct") is not True:
        return "the record names direct rounding, which this run did not seal"
    if lth.get("publication_direct") is True and not flag("pub.xdirect") \
            and not (lth.get("publication_direct_fallback") is True and flag("pub.xfallback")):
        return "this run sealed direct rounding and the record does not name it"
    if flag("pub.xdelta") and lth.get("exact_publication") is not True:
        return "the record names an exact delta blob, which this run did not seal"
    return ""


def router_publication_mode_divergence(sealed: Mapping[str, Any] | None, stats: Any) -> str:
    """"" when the additive rule a ROUTER fragment's UPDATE record names (`pub.router_avg.xadd*`) is the one
    the run SEALED (`legacy_trunk_home.router_additive`), or neither names one; else what differs. As for
    the regular fragments (`publication_mode_divergence`): the rule decides what a router version publishes
    and what stays in the home's remainder of the gate weights, so it is the sealed run object's to say."""
    lth = sealed if isinstance(sealed, Mapping) else {}
    st = stats if isinstance(stats, Mapping) else {}
    named = float(st.get("pub.router_avg.xadd", 0.0) or 0.0) == 1.0
    sealed_ra = lth.get("router_additive")
    if not named and sealed_ra is None:
        return ""
    if sealed_ra is None:
        return "the record names the additive router publication, which this run did not seal"
    if not named:
        return "this run sealed the additive router publication and the record does not name it"
    from mesh.runtime.trunk_syncer import pub_additive as _pa   # the sealed map's schema only
    want = _pa.validate_sealed(sealed_ra).stats()
    got = {k: st.get(f"pub.router_avg.{k}") for k in want}
    bad = sorted(k for k in want if got[k] is None or float(got[k]) != float(want[k]))
    head = "pub.router_avg."
    extra = sorted(k[len(head):] for k in st if k.startswith(head + "xadd_") and k[len(head):] not in want
                   and k[len(head):] not in _PUBLICATION_MEASURED_STATS)
    if bad or extra:
        return (f"sealed {json.dumps({k: float(v) for k, v in sorted(want.items())})}, the record says "
                f"{json.dumps({k: (None if got.get(k) is None else float(got[k])) for k in sorted(want)})}"
                + (f" and also names {extra}" if extra else ""))
    return ""


# Statistics an additive or grid publication MEASURES (not parameters of the rule): never compared with the sealed map.
_PUBLICATION_MEASURED_STATS = frozenset({
    "xadd_carried", "xadd_side", "xadd_eligible", "xadd_energy_share", "xadd_outliers", "xadd_step_norm",
    "xadd_cap_scale", "xadd_cap_dropped_norm", "xadd_cap_bound", "xadd_cap_target",
    "xadd_remainder_shift",                                    # the shift: chosen per version
    "xadd_hot_blocks",                                         # how many blocks the hot rule found in a version
})


def remainder_shift_of_record(stats: Any) -> int:
    """How much of the carried remainder an additive version released (the home's remainder budget,
    publish.py): 0 everything, j in 1..16 the remainder divided by 2^j, 17 nothing. As the record says it.
    On a run that sealed its aggregate bounds (`sealed_aggregate_bounds_of`) the checker derives the shift
    itself (`derive_remainder_shift`) and this value must equal it; on a run that sealed none the checker
    cannot decide it and rebuilds the version from the record's. Any other value raises."""
    if not isinstance(stats, Mapping) or "pub.xadd_remainder_shift" not in stats:
        return 0
    raw = float(stats["pub.xadd_remainder_shift"])
    if not raw.is_integer() or not 0 <= int(raw) <= 17:
        raise ValueError(f"pub.xadd_remainder_shift must be a whole number 0..17, the record says {raw!r}")
    return int(raw)


def additive_values_to_publish(d_total: np.ndarray, residual: np.ndarray, shift: int) -> np.ndarray:
    """What an additive version with that shift publishes from: D + R / 2^shift, one fp32 addition per
    value (R / 2^shift is exact), or D alone for shift 17."""
    d32 = np.asarray(d_total, dtype=np.float32)
    if shift >= 17:
        return d32.copy()
    return (d32 + np.asarray(residual, dtype=np.float32) * np.float32(2.0 ** -int(shift))).astype(np.float32, copy=False)


_AGGREGATE_BOUND_KEYS = ("max_aggregate_rms_ppb", "max_aggregate_abs_ppb", "max_cumulative_rms_ppb", "cumulative_window")


def sealed_aggregate_bounds_of(lth: Any) -> tuple[float, float, float, int] | None:
    """(largest root mean square, largest single change, largest sum of root mean squares over the window,
    the window) of what a published version may displace, when the run SEALED its home's aggregate bounds
    (`legacy_trunk_home.max_aggregate_rms_ppb`, `max_aggregate_abs_ppb`, `max_cumulative_rms_ppb` in parts
    per billion, `cumulative_window`); None when it sealed none. This checker's own reading of the four
    integers: the bound is the integer divided by 1e9."""
    if not isinstance(lth, Mapping) or not any(k in lth for k in _AGGREGATE_BOUND_KEYS):
        return None
    vals = [lth.get(k) for k in _AGGREGATE_BOUND_KEYS]
    if any(type(v) is not int or v < 1 for v in vals):
        raise ValueError(f"the sealed aggregate bounds must be four positive integers, sealed together: {vals!r}")
    return (vals[0] / 1_000_000_000.0, vals[1] / 1_000_000_000.0, vals[2] / 1_000_000_000.0, int(vals[3]))


def aggregate_displacement(new_f32: np.ndarray, old_f32: np.ndarray) -> tuple[float, float]:
    """(root mean square, largest magnitude) of new - old as the home's bounds judge them under sealed
    `outer_arithmetic`: the fp32 difference, its squares summed in double precision in a fixed order."""
    disp = np.asarray(new_f32, dtype=np.float32) - np.asarray(old_f32, dtype=np.float32)
    if disp.size == 0:
        return 0.0, 0.0
    if not bool(np.all(np.isfinite(disp))):
        return float("inf"), float("inf")
    d64 = disp.astype(np.float64)
    return math.sqrt(float(np.sum(d64 * d64, dtype=np.float64)) / float(disp.size)), float(np.max(np.abs(disp)))


def derive_remainder_shift(values_full: np.ndarray, d_total: np.ndarray, residual: np.ndarray, old_f32: np.ndarray,
                           old_raw: bytes, additive: Any, bounds: tuple[float, float, float, int],
                           history: Sequence[float], publish: Any) -> int:
    """The remainder shift an additive version must carry under SEALED aggregate bounds: this checker's own
    run of the home's rule (publish.py, "which j"), with this checker's own publication arithmetic
    (`publish`: the stand-alone checker's `_independent_additive_publication`).

    A candidate is admissible when its displacement is inside the per-version bounds and leaves
    min(max rms, max cumulative / 2) free under the cumulative bound. 0: no remainder was carried, or the
    full intended change D + R is admissible. Otherwise D + R / 2^j: j = 16 not admissible: 17 (D alone);
    else the bisection between 0 and 16 whose upper end stays admissible. `history`: the root mean squares
    of the fragment's earlier versions, oldest first."""
    max_rms, max_abs, max_cum, window = bounds
    d32 = np.asarray(d_total, dtype=np.float32)
    r32 = np.asarray(residual, dtype=np.float32)
    old = np.asarray(old_f32, dtype=np.float32)
    keep = max(0, int(window) - 1)
    hist = [float(x) for x in history][-keep:] if keep else []
    reserve = min(float(max_rms), float(max_cum) / 2.0) if math.isfinite(float(max_cum)) else 0.0

    def breaches(part: np.ndarray, free: float) -> bool:
        # (a rule with a sealed remainder cap needs the step and the carry; the cap scales the remainder AFTER
        # the version and changes nothing of what a candidate publishes: only the published state is read here)
        new_f32, _raw, _res = publish(old, old_raw, np.asarray(part, dtype=np.float32), additive, step=d32, carry=r32)
        rms, largest = aggregate_displacement(new_f32, old)
        if not math.isfinite(rms):
            return True
        return rms > float(max_rms) or largest > float(max_abs) or float(sum(hist)) + rms > float(max_cum) - float(free)

    if not bool(np.any(r32)) or not breaches(values_full, reserve):
        return 0
    if breaches(additive_values_to_publish(d32, r32, 16), reserve):
        return 17
    lo, hi = 0, 16
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if breaches(additive_values_to_publish(d32, r32, mid), reserve):
            lo = mid
        else:
            hi = mid
    return hi


def _additive_of_record(stats: Any) -> tuple[int, int] | None:
    """(values per block, form) when a record's statistics say its Pub' was published as a sparse additive
    update (sealed publication_additive); None otherwise."""
    if not isinstance(stats, Mapping) or float(stats.get("pub.xadd", 0.0) or 0.0) != 1.0:
        return None
    base = (int(stats["pub.xadd_per_block"]), int(stats["pub.xadd_form"]))
    more = tuple(int(stats.get(f"pub.xadd_{k}", 0) or 0) for k in ("outlier_x8", "cap_x8", "keep_x256"))
    hot = tuple(int(stats.get(f"pub.xadd_{k}", 0) or 0) for k in ("hot_x8", "hot_per_block"))
    if any(hot):
        return base + more + hot
    return base + more if any(more) else base


class _IndependentFragmentMachine:
    """Standalone pure-NumPy state machine for one trunk fragment."""

    def __init__(
        self,
        *,
        layout: SyntheticFragmentLayout,
        pub_raw: bytes,
        policy: IndependentPolicy,
    ) -> None:
        self.layout = layout
        self.policy = policy
        self.is_router = layout.is_router_fragment
        self.is_router_fp32 = self.is_router and any(
            k.key.endswith("router.qb_beta") or k.key.startswith("qb_beta.") for k in layout.keys
        )
        if self.is_router_fp32:
            self.pub_f32 = np.frombuffer(pub_raw, dtype=np.float32).copy()
        else:
            self.pub_f32 = _bf16_bytes_to_f32(pub_raw)
        self.pub_raw = bytes(pub_raw)
        self.digest = fragment_digest_from_raw_bytes(layout, self.pub_raw, is_fp32=self.is_router_fp32)
        self.residual = np.zeros(layout.numel, dtype=np.float32)
        self.cls_state: dict[str, _ClassState] = {
            c: _ClassState(u=np.zeros(layout.numel, dtype=np.float32))
            for c in layout.classes
            if c in (_CLS_RDA, _CLS_AVG)
        }

    def step_router_avg(self, snapshots: Sequence[tuple[int, bytes]]) -> str:
        """Compute equal-weight mean of router snapshots in sorted node_id order."""
        ordered = sorted(snapshots, key=lambda x: int(x[0]))
        if not ordered:
            raise ValueError("empty router_avg cohort")
        acc = np.zeros(self.layout.numel, dtype=np.float32)
        for _nid, raw in ordered:
            _meta, vals = _decode_router_snapshot_raw(raw)
            acc = acc + vals.astype(np.float32, copy=False)
        mean_f32 = acc / np.float32(len(ordered))
        if self.is_router_fp32:
            self.pub_f32 = mean_f32.astype(np.float32, copy=True)
            self.pub_raw = np.ascontiguousarray(self.pub_f32, dtype=np.float32).tobytes()
        else:
            self.pub_f32, self.pub_raw = _f32_round_bf16_f32(mean_f32)
        self.digest = fragment_digest_from_raw_bytes(self.layout, self.pub_raw, is_fp32=self.is_router_fp32)
        return self.digest

    def step_router_avg_guarded(
        self,
        snapshots: Sequence[tuple[int, bytes]],
        baseline: "_GuardNormBaseline",
        gp: "IndependentGuardPolicy",
    ) -> tuple[str, set[int]]:
        """Router average under the sealed guards over every snapshot the guards screened. Returns
        (digest, node ids the guards keep)."""
        ordered = sorted(snapshots, key=lambda x: int(x[0]))
        if not ordered:
            raise ValueError("empty router_avg cohort")
        vals = [_decode_router_snapshot_raw(raw)[1].astype(np.float32, copy=False) for _nid, raw in ordered]
        value, kept, norms, shifted = _guard_router_mean(self.pub_f32, vals, baseline, gp)
        keep = {int(ordered[i][0]) for i, ok in enumerate(kept) if ok}
        if value is None:
            return self.digest, keep
        baseline.commit(norms, shifted)
        if self.is_router_fp32:
            self.pub_f32 = value.astype(np.float32, copy=True)
            self.pub_raw = np.ascontiguousarray(self.pub_f32, dtype=np.float32).tobytes()
        else:
            self.pub_f32, self.pub_raw = _f32_round_bf16_f32(value.astype(np.float32, copy=False))
        self.digest = fragment_digest_from_raw_bytes(self.layout, self.pub_raw, is_fp32=self.is_router_fp32)
        return self.digest, keep

    def step_regular(
        self,
        *,
        version: int,
        contributors: Sequence[dict[str, Any]],
        w_full: float,
        min_cohort_eff: int,
        extra_rda_evidence: Sequence[tuple[float, float]] = (),
        cohort_evidence: Mapping[str, tuple[int, float]] | None = None,
        additive: tuple[int, int] | None = None,
        remainder_shift: int = 0,
    ) -> tuple[str, dict[str, float]]:
        """Execute merge + outer + HQ4 publish + bf16 install in pure NumPy.

        ``additive``: (values per block, form) when the record says its Pub' was published as a sparse
        additive update (sealed publication_additive); None otherwise.

        ``contributors`` is a list of dicts with:
          node_id, weight, per_class_packets (cls -> (fresh_bytes, debt_bytes, g_norm, e_norm)),
          density_env.
        """
        pol = self.policy
        ordered = sorted(contributors, key=lambda x: int(x["node_id"]))
        radial = pol.effective_radial_target()

        # Precompute rda evidence (g_norm > 0 proxy for avg class, exact decoded for rda)
        rda_ev_nodes: list[tuple[float, float]] = []
        for c in ordered:
            rda_pkt = c["packets"].get(_CLS_RDA)
            ev_w = float(c.get("ev_weight", c["weight"]))  # sealed guards: evidence keeps the unguarded weight
            if rda_pkt is not None and float(rda_pkt[2]) > 0.0 and ev_w > 0.0:
                rda_ev_nodes.append((ev_w, float(c.get("density", 0.0))))
        rda_ev_nodes.extend((float(w), float(d)) for w, d in extra_rda_evidence)

        d_total = np.zeros(self.layout.numel, dtype=np.float32)
        s_debt_by_cls: dict[str, float] = {}

        for cls_name in sorted(self.layout.classes):
            if cls_name not in (_CLS_RDA, _CLS_AVG):
                continue
            acc_q = np.zeros(self.layout.numel, dtype=np.float32)
            acc_u = np.zeros(self.layout.numel, dtype=np.float32)
            acc_d = np.zeros(self.layout.numel, dtype=np.float32)
            any_debt = False
            sum_w_all = 0.0
            sum_w_nz = 0.0
            sum_wn = 0.0
            sum_we = 0.0
            sum_wg = 0.0
            n_nonzero = 0
            dens_w: dict[float, float] = {}
            class_numel = sum(ks.numel for ks in self.layout.keys_for_class(cls_name))

            for c in ordered:
                pkt = c["packets"].get(cls_name)
                if pkt is None:
                    continue
                w = float((c.get("cls_weight") or {}).get(cls_name, c["weight"]))
                if not (math.isfinite(w) and w > 0.0):
                    continue
                fresh_b, debt_b, g_norm, e_norm = pkt
                if debt_b and not pol.debt_lane:
                    debt_b = b""
                f_idx, f_vals, f_dens = _decode_csrc_to_sparse_coords(fresh_b, self.layout, cls_name)
                if cls_name == _CLS_RDA:
                    f_vals = f_vals * np.float32(g_norm)
                else:
                    cls_clip = float((c.get("cls_clip") or {}).get(cls_name, 1.0))
                    if cls_clip < 1.0 - 1e-9:
                        f_vals = f_vals * np.float32(cls_clip)
                sent = _f64_norm(f_vals) if f_vals.size > 0 else 0.0
                d_idx = np.zeros(0, dtype=np.int64)
                d_vals = np.zeros(0, dtype=np.float32)
                if debt_b:
                    d_idx, d_vals, _ = _decode_csrc_to_sparse_coords(debt_b, self.layout, cls_name)
                    if d_vals.size > 0:
                        any_debt = True

                sum_w_all += w
                if g_norm > 0.0:
                    sum_we += w * float(e_norm)
                    sum_wg += w * float(g_norm)
                if not (sent > 0.0) or not math.isfinite(sent):
                    if d_vals.size > 0:
                        acc_d[d_idx] = acc_d[d_idx] + d_vals * np.float32(w)
                    continue
                n_i = float(g_norm) if radial == "raw" else float(sent)
                if math.isfinite(pol.rms_clip):
                    n_i = min(n_i, float(pol.rms_clip) * math.sqrt(float(class_numel)))
                n_nonzero += 1
                sum_w_nz += w
                sum_wn += w * n_i
                dens_w[float(f_dens)] = dens_w.get(float(f_dens), 0.0) + w
                # Sequential fp32 scatter-add in sorted node_id order (matching REDUCTION spec)
                if f_vals.size > 0:
                    acc_q[f_idx] = acc_q[f_idx] + f_vals * np.float32(w)
                    acc_u[f_idx] = acc_u[f_idx] + f_vals * np.float32(w / sent)
                if d_vals.size > 0:
                    acc_d[d_idx] = acc_d[d_idx] + d_vals * np.float32(w)

            if cls_name == _CLS_RDA:
                n_rda, sum_w_rda = n_nonzero, sum_w_nz
            else:
                n_rda = len(rda_ev_nodes)
                sum_w_rda = float(sum(w for w, _ in rda_ev_nodes))
                if cohort_evidence is not None and cls_name in cohort_evidence:
                    # sealed guards: the cohort size and weight behind `mass`, judged by the caller
                    n_rda, sum_w_rda = int(cohort_evidence[cls_name][0]), float(cohort_evidence[cls_name][1])

            if pol.memory_mode == "candidate":
                if w_full <= 0.0:
                    raise ValueError("candidate memory_mode requires w_full > 0")
                mass = min(1.0, sum_w_rda / float(w_full))
            else:
                mass = 1.0

            rho = (sum_we / sum_wg) if sum_wg > 0.0 else math.nan
            amp_max = pol.rda_amp_at(version)
            if dens_w:
                density_used = sorted(dens_w.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            else:
                density_used = pol.sensitive_density if cls_name == _CLS_AVG else pol.density_at_step(version * pol.H)

            if n_nonzero == 0:
                F = np.zeros(self.layout.numel, dtype=np.float32)
                F_norm = 0.0
                cancelled = False
            else:
                inv = np.float32(1.0 / sum_w_nz)
                qbar = acc_q * inv
                u_dir = acc_u * inv
                cons = _f64_norm(u_dir)
                qbar_norm = _f64_norm(qbar)
                n_mean = sum_wn / sum_w_nz
                cancelled = False
                if cls_name == _CLS_AVG or pol.merge_rule == "mean" or n_rda < int(min_cohort_eff):
                    F = qbar
                    F_norm = qbar_norm
                    cancelled = (qbar_norm == 0.0)
                elif cons <= _CONS_EPS and qbar_norm > 0.0 and pol.memory_mode == "candidate":
                    F = qbar
                    F_norm = qbar_norm
                elif qbar_norm == 0.0 or cons <= _CONS_EPS:
                    F = np.zeros(self.layout.numel, dtype=np.float32)
                    F_norm = 0.0
                    cancelled = True
                else:
                    if pol.memory_mode == "dd_plain":
                        radius = n_mean
                    elif pol.rda_cap_ref == "qbar":
                        radius = min(n_mean, amp_max * qbar_norm)
                    else:
                        radius = n_mean * min(1.0, amp_max * cons)
                    F = u_dir * np.float32(radius / cons)
                    F_norm = float(radius)

            Dd = (acc_d * np.float32(1.0 / sum_w_all)) if (any_debt and sum_w_all > 0.0) else np.zeros(self.layout.numel, dtype=np.float32)

            # ---- Independent Outer Step ----
            cs = self.cls_state[cls_name]
            u0 = cs.u
            u_norm = _f64_norm(u0)
            dd_norm = _f64_norm(Dd)
            denom = F_norm * u_norm
            cos = 0.0 if denom <= _F32_TINY else max(-1.0, min(1.0, _f64_dot(F, u0) / denom))
            boundary = max(1, int(version))
            progress = 1.0 if pol.ramp_boundaries <= 1 else min(1.0, (boundary - 1) / float(pol.ramp_boundaries - 1))
            sens = float(pol.sensitive_momentum_scale) if cls_name == _CLS_AVG else 1.0
            eta = float(pol.outer_lr)
            candidate_arm = pol.memory_mode == "candidate"
            damping = pol.damping_enabled() and pol.memory_mode != "dd_plain"
            r0 = cs.frozen_r0(density_used) if damping else None

            xs = 0.0
            if pol.memory_mode == "dd_plain":
                mu_eff = float(pol.dd_plain_momentum)
                u_stored = u0
                mom_cap_ratio = 1.0
                debt_cap_ratio = 1.0
                stale_cap_ratio = 1.0
            else:
                gate = min(
                    1.0,
                    max(
                        0.0,
                        (cos - pol.momentum_alignment_floor)
                        / (pol.momentum_alignment_full - pol.momentum_alignment_floor),
                    ),
                )
                if candidate_arm and u_norm == 0.0 and F_norm > 0.0:
                    gate = 1.0
                mu_max = _lin_ramp(pol.momentum_start, pol.momentum_end, progress)
                if pol.memory_mode == "ef_only":
                    mu_max = 0.0
                if pol.outer_momentum_rule == "force_apply_0.9_capped":
                    mu_max = 0.9
                    gate = 1.0
                mu_eff = mu_max * gate * sens
                u_stored = (u0 * np.float32(pol.negative_momentum_decay)) if cos < 0.0 else u0
                mom_cap_ratio = _lin_ramp(pol.momentum_cap_start, pol.momentum_cap_end, progress)
                debt_cap_ratio = _lin_ramp(pol.debt_offer_cap_start, pol.debt_offer_cap_end, progress)
                stale_cap_ratio = _lin_ramp(pol.combined_stale_cap_start, pol.combined_stale_cap_end, progress)

            eff_mass = mass if candidate_arm else 1.0
            if F_norm == 0.0:
                u_new = u_stored * np.float32(mu_eff)
                M = np.zeros_like(F)
                dd_applied = np.zeros_like(F)
                s_debt = 0.0 if dd_norm > 0.0 else 1.0
            else:
                intake = (F * np.float32(eff_mass)) if eff_mass != 1.0 else F
                u_new = (u_stored * np.float32(mu_eff)) + intake
                M = u_new * np.float32(mu_eff)
                dd_applied = Dd.copy()
                if pol.memory_mode == "dd_plain":
                    s_debt = 1.0
                else:
                    cap_mom = F_norm * mom_cap_ratio * sens
                    if damping and r0 is not None and r0 > 0.0 and math.isfinite(rho):
                        xs = min(1.0, max(0.0, (rho - r0) / r0))
                    cap_mom_eff = cap_mom * (1.0 - xs)
                    m_norm = _f64_norm(M)
                    scale_m = min(1.0, cap_mom_eff / max(m_norm, _F32_TINY))
                    if scale_m != 1.0:
                        M = M * np.float32(scale_m)
                        u_new = u_new * np.float32(scale_m)
                    cap_debt = F_norm * debt_cap_ratio * sens
                    if dd_norm > 0.0:
                        s_pre = min(1.0, cap_debt / max(dd_norm, _F32_TINY))
                        if s_pre != 1.0:
                            dd_applied = dd_applied * np.float32(s_pre)
                        cap_stale = F_norm * stale_cap_ratio * sens
                        s_stale = _independent_max_debt_scale(M, dd_applied, cap_stale, fixed_order=pol.outer_arithmetic >= 1)
                        if s_stale != 1.0:
                            dd_applied = dd_applied * np.float32(s_stale)
                        s_debt = s_pre * s_stale
                    else:
                        s_debt = 1.0

            d_exact = (F + dd_applied) * np.float32(eta)
            d_cls = d_exact + (M * np.float32(eta))
            d_total = d_total + d_cls

            cs.u = u_new
            cs.observe_rho(rho, density_used, pol.r0_warmup_versions, pol.r0_track_alpha)
            cs.versions += 1
            s_debt_by_cls[cls_name] = float(s_debt)

        # ---- Independent Publication (Residual + HQ4 + bf16 RNE) ----
        values = d_total.copy()
        if pol.publication_residual:
            values = values + self.residual
        if additive is not None:
            # sealed publication_additive: the record names the rule. The arithmetic is the stand-alone
            # checker's own (scripts/trunk_independent_oracle.py: a loop over blocks, a sort, frexp and
            # ldexp; nothing imported from the home). Imported here, when a record asks for it: that
            # module imports this one.
            from scripts.trunk_independent_oracle import _independent_additive_publication
            old_f32 = self.pub_f32
            part = values
            _bnd = getattr(pol, "aggregate_bounds", None) if (pol.publication_residual and pol.outer_arithmetic >= 1) else None
            if _bnd is not None:
                # The run SEALED its aggregate bounds: how much of the carried remainder this version releases
                # is derived here, by the home's rule and this checker's arithmetic. The record's shift must
                # be that one (a home that releases less than the rule says holds back what learners sent).
                _hist = getattr(self, "_agg_rms_history", None)
                if _hist is None:
                    _hist = self._agg_rms_history = []
                _derived = derive_remainder_shift(values, d_total, self.residual, old_f32, self.pub_raw, additive, _bnd,
                                                  _hist, _independent_additive_publication)
                if _derived != int(remainder_shift or 0):
                    raise ValueError(
                        f"pub.xadd_remainder_shift: the record says {int(remainder_shift or 0)}, the sealed "
                        f"aggregate bounds give {_derived}")
            if remainder_shift and pol.publication_residual:
                # the home released only a part of the carried remainder in this version (its remainder budget)
                part = additive_values_to_publish(d_total, self.residual, remainder_shift)
            self.pub_f32, self.pub_raw, new_res = _independent_additive_publication(
                old_f32, self.pub_raw, part.astype(np.float32, copy=False), additive,
                step=d_total, carry=(self.residual if pol.publication_residual else None),
                # what was not released stays: the remainder is the FULL intended change minus what moved (and
                # a sealed remainder cap then scales THAT remainder, as the home does after its version)
                remainder_of=(values.astype(np.float32, copy=False) if (remainder_shift and pol.publication_residual) else None))
            if _bnd is not None:
                _rms, _largest = aggregate_displacement(self.pub_f32, old_f32)
                _keep = max(0, int(_bnd[3]) - 1)
                _window = float(sum(([float(x) for x in _hist][-_keep:] if _keep else []))) + _rms
                if _rms > _bnd[0] or _largest > _bnd[1] or _window > _bnd[2]:
                    raise ValueError(
                        f"this version displaces more than the sealed aggregate bounds allow (rms {_rms!r}, largest "
                        f"{_largest!r}, window {_window!r} against {_bnd!r}): an honest home halts such a round")
                _hist.append(_rms)
            if pol.publication_residual:
                self.residual = new_res
            self.digest = fragment_digest_from_raw_bytes(self.layout, self.pub_raw, is_fp32=False)
            return self.digest, s_debt_by_cls
        deq = _independent_hq4_quantize_dequantize(values, self.layout, pol.block_size)
        new_f32_pre = self.pub_f32 + deq
        new_f32, new_raw = _f32_round_bf16_f32(new_f32_pre)
        disp = new_f32 - self.pub_f32
        if pol.publication_residual:
            self.residual = (values - disp).astype(np.float32, copy=False)
        self.pub_f32 = new_f32
        self.pub_raw = new_raw
        self.digest = fragment_digest_from_raw_bytes(self.layout, self.pub_raw, is_fp32=False)
        return self.digest, s_debt_by_cls


# ---------------------------------------------------------------------------
# Sealed update guards: an independent model
# ---------------------------------------------------------------------------
# With an `update_guards` block sealed in the run object the trunk home changes what it folds:
# it clips an offer whose norm is above a running bound, scales each contributor's weight
# (new-identity ramp, direction agreement), caps the share of cohort weight any one identity or
# all new identities together may hold, caps the residual norm it reports, and averages router
# snapshots as clipped displacements. Everything below re-derives those numbers from the sealed
# parameters, the rebuilt offers and the committed record chain. Nothing here calls the guards'
# own code; the only import is the sealed-parameter schema (`validate_policy`), used to read the
# block exactly as every other reader of the run object does.
_GUARD_SKETCH_DIM = 8192
_GUARD_COHERENCE_FLOOR = 0.08
_GUARD_MAD_TO_STD = 1.4826
_GUARD_MAX_DOWN_STEP = 2.0
_GUARD_SHARE_MIN_COHORT = 4
_GUARD_MIX_1 = 0x9E3779B97F4A7C15
_GUARD_MIX_2 = 0xBF58476D1CE4E5B9


@dataclass(frozen=True)
class IndependentGuardPolicy:
    """The sealed `update_guards` numbers the oracle needs, as floats."""

    norm_guard_enabled: bool
    norm_warmup_rounds: int
    norm_mad_window: int
    norm_floor: float
    norm_prior_rda: float
    norm_prior_avg: float
    norm_prior_router: float
    norm_prior_max_drift: float
    norm_max_step_ratio: float
    norm_reject_mad_mult: float
    norm_hard_mult: float
    norm_clip_mult: float
    max_elem_abs: float
    max_g_norm: float
    max_e_norm_ratio: float
    direction_guard_enabled: bool
    direction_hard_reject: bool
    direction_min_weight_scale: float
    direction_min_coherence: float
    direction_min_cohort: int
    direction_min_cosine: float
    direction_min_sign_agree: float
    direction_mac_numeric_tol: float
    max_weight_share: float
    young_ramp_rounds: int
    young_initial_weight: float
    young_cohort_max_share: float
    aggregation_mode: str
    duplicate_guard_enabled: bool = False
    near_dup_cosine: float = 0.995
    near_dup_max_cluster_size: int = 2
    near_dup_action: str = "downweight_cluster"
    duplicate_window_rounds: int = 1
    norm_all_reject_recovery_rounds: int = 1
    throttle_after_rejections: int = 3
    quarantine_after_rejections: int = 4
    enforce_grant_scope: bool = False
    require_grant_ids: bool = False
    tokens_per_step: int = 4096
    not_modelled: tuple[str, ...] = ()
    reputation_enabled: bool = True
    physical_inner_lr: float = 0.0
    physical_norm_safety: float = 5.0
    # refusals by the reference machine (loss probe, recomputation of a window) are in no record
    reference_strikes_sealed: bool = False
    # the reputation ledger and the ramp are a function of the record chain (mesh/guards/recorded_ledger.py)
    recorded_ledger: bool = False

    @classmethod
    def from_sealed(cls, raw: Mapping[str, Any] | None) -> "IndependentGuardPolicy | None":
        if raw is None:
            return None
        from mesh.control.update_guards import validate_policy  # sealed-parameter schema only

        v = validate_policy(raw)
        if v.get("enabled") is not True:
            return None

        def ppm(key: str) -> float:
            return float(v[key]) / 1_000_000.0

        skipped: list[str] = []
        if str(v.get("aggregation_mode")) not in ("norm_clipped_mean", "weighted_mean"):
            skipped.append(f"aggregation_mode={v.get('aggregation_mode')}")
        if tuple(v.get("norm_stage_boundaries") or ()):
            skipped.append("norm_stage_boundaries")
        if bool(v.get("duplicate_guard_enabled")) and str(v.get("exact_dup_action")) != "flag_and_downweight":
            skipped.append(f"exact_dup_action={v.get('exact_dup_action')}")
        return cls(
            norm_guard_enabled=bool(v["norm_guard_enabled"]),
            norm_warmup_rounds=int(v["norm_warmup_rounds"]),
            norm_mad_window=int(v["norm_mad_window"]),
            norm_floor=ppm("norm_floor_ppm"),
            norm_prior_rda=ppm("norm_prior_rda_ppm"),
            norm_prior_avg=ppm("norm_prior_avg_ppm"),
            norm_prior_router=ppm("norm_prior_router_ppm"),
            norm_prior_max_drift=ppm("norm_prior_max_drift_ppm"),
            norm_max_step_ratio=ppm("norm_max_step_ratio_ppm"),
            norm_reject_mad_mult=ppm("norm_reject_mad_mult_ppm"),
            norm_hard_mult=ppm("norm_hard_mult_ppm"),
            norm_clip_mult=ppm("norm_clip_mult_ppm"),
            max_elem_abs=ppm("max_elem_abs_ppm"),
            max_g_norm=ppm("max_g_norm_ppm"),
            max_e_norm_ratio=ppm("max_e_norm_ratio_ppm"),
            direction_guard_enabled=bool(v["direction_guard_enabled"]),
            direction_hard_reject=bool(v["direction_hard_reject"]),
            direction_min_weight_scale=ppm("direction_min_weight_scale_ppm"),
            direction_min_coherence=ppm("direction_min_coherence_ppm"),
            direction_min_cohort=int(v["direction_min_cohort"]),
            direction_min_cosine=ppm("direction_min_cosine_ppm"),
            direction_min_sign_agree=ppm("direction_min_sign_agree_ppm"),
            direction_mac_numeric_tol=ppm("direction_mac_numeric_tol_ppm"),
            max_weight_share=ppm("max_weight_share_ppm"),
            young_ramp_rounds=max(0, int(v["young_ramp_rounds"])),
            young_initial_weight=min(1.0, max(0.01, ppm("young_initial_weight_ppm"))),
            young_cohort_max_share=ppm("young_cohort_max_share_ppm"),
            aggregation_mode=str(v["aggregation_mode"]),
            duplicate_guard_enabled=bool(v["duplicate_guard_enabled"]),
            near_dup_cosine=ppm("near_dup_cosine_ppm"),
            near_dup_max_cluster_size=int(v["near_dup_max_cluster_size"]),
            near_dup_action=str(v["near_dup_action"]),
            duplicate_window_rounds=int(v["duplicate_window_rounds"]),
            norm_all_reject_recovery_rounds=int(v["norm_all_reject_recovery_rounds"]),
            throttle_after_rejections=int(v["throttle_after_rejections"]),
            quarantine_after_rejections=int(v["quarantine_after_rejections"]),
            enforce_grant_scope=bool(v.get("enforce_grant_scope")),
            require_grant_ids=bool(v.get("require_grant_ids")),
            tokens_per_step=int(v["tokens_per_step"]),
            not_modelled=tuple(skipped),
            reputation_enabled=bool(v.get("reputation_enabled", True)),
            physical_inner_lr=float(v.get("physical_inner_lr_ppm", 0) or 0) / 1_000_000.0,
            physical_norm_safety=float(v.get("physical_norm_safety_ppm", 5_000_000) or 0) / 1_000_000.0,
            reference_strikes_sealed=(bool(v.get("loss_probe_enabled")) or str(v.get("math_validation_mode", "off")) != "off"),
            recorded_ledger=bool(v.get("recorded_ledger", False)),
        )

    def ramp_scale(self, accepted_rounds: int) -> float:
        """Weight scale of an identity with this many earlier accepted rounds."""
        r = self.young_ramp_rounds
        if r <= 0 or accepted_rounds >= r:
            return 1.0
        return self.young_initial_weight + (1.0 - self.young_initial_weight) * (float(accepted_rounds) / float(r))

    def norm_prior(self, cls_name: str) -> float:
        return {
            _CLS_RDA: self.norm_prior_rda, _CLS_AVG: self.norm_prior_avg, ROUTER_AVG_FAMILY: self.norm_prior_router,
        }.get(cls_name, 0.0)


def _guard_cap_young(weights: Mapping[str, float], young: set, max_young_share: float) -> dict[str, float]:
    """All new identities together hold at most `max_young_share` of the cohort weight, when at
    least one established identity is present."""
    out = {k: float(v) for k, v in weights.items() if math.isfinite(float(v)) and float(v) > 0.0}
    if not out or not young or not (0.0 < max_young_share < 1.0):
        return out
    young_sum = sum(v for k, v in out.items() if k in young)
    mature_sum = sum(v for k, v in out.items() if k not in young)
    if young_sum <= 0.0 or mature_sum <= 0.0:
        return out
    if young_sum / (young_sum + mature_sum) <= max_young_share + 1e-12:
        return out
    scale = ((max_young_share / (1.0 - max_young_share)) * mature_sum) / young_sum
    return {k: (v * scale if k in young else v) for k, v in out.items()}


def _guard_cap_shares(weights: Mapping[str, float], max_share: float) -> dict[str, float]:
    """No identity holds more than `max(max_share, 1/n)` of the cohort weight (cohorts of 4 and up)."""
    out = {k: float(v) for k, v in weights.items() if math.isfinite(float(v)) and float(v) > 0.0}
    n = len(out)
    if n < _GUARD_SHARE_MIN_COHORT or not (0.0 < max_share < 1.0):
        return out
    cap = max(float(max_share), 1.0 / n)
    if cap >= 1.0 - 1e-12:
        return out
    capped: dict[str, float] = {}
    free = dict(out)
    for _ in range(n):
        if not free or len(capped) * cap >= 1.0 - 1e-12:
            break
        free_sum = sum(free.values())
        if free_sum <= 0.0:
            break
        cap_val = cap * (free_sum / (1.0 - len(capped) * cap))
        over = [k for k, v in free.items() if v > cap_val * (1.0 + 1e-12)]
        if not over:
            for k in capped:
                capped[k] = cap_val
            free.update(capped)
            return free
        for k in over:
            capped[k] = cap_val
            free.pop(k, None)
    avg = sum(out.values()) / n
    return {k: avg for k in out}


def _guard_weights_forward(
    base: Mapping[str, float], rounds: Mapping[str, int], gp: IndependentGuardPolicy,
) -> dict[str, float]:
    """Cohort weights the guards produce from pre-ramp weights and each identity's accepted rounds."""
    raw = {k: float(base[k]) * gp.ramp_scale(int(rounds[k])) for k in base}
    young = {k for k in base if gp.young_ramp_rounds > 0 and int(rounds[k]) < gp.young_ramp_rounds}
    return _guard_cap_shares(_guard_cap_young(raw, young, gp.young_cohort_max_share), gp.max_weight_share)


def _guard_close(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= max(1e-6, 1e-6 * abs(float(b)))


def _guard_explain_weights(
    base: Mapping[str, float],
    recorded: Mapping[str, float],
    bounds: Mapping[str, tuple[int, int]],
    gp: IndependentGuardPolicy,
) -> tuple[dict[str, int] | None, str]:
    """Find each identity's count of earlier accepted rounds such that the sealed ramp and caps
    give the recorded weights BIT FOR BIT. The count lives in the home's own state and is not in any
    record; the chain bounds it (`bounds`: at least its earlier accepted rounds on this fragment,
    at most its accepted rounds anywhere). Returns (counts, "") or (None, why).

    The search is over the structure the sealed rule has, and is complete for it:
      * an identity the per-identity cap does not bind has `recorded / base` = its ramp value, times ONE
        factor common to all new identities when the cap on all new identities binds. With one such
        identity's position tried at every ramp step the common factor is known, and with it every
        other free identity's position;
      * the identities the per-identity cap binds all hold the highest recorded weight, and there are
        fewer than 1 / cap of them. Their own ratio says nothing about their position (it moves the
        other weights through the sums): every position inside their bounds is tried.
    A candidate counts only if the forward rule gives exactly the recorded bits for every identity."""
    keys = list(base)
    r_max = int(gp.young_ramp_rounds)
    if not keys:
        return {}, ""

    def exact(rounds: Mapping[str, int]) -> bool:
        got = _guard_weights_forward(base, rounds, gp)
        return len(got) == len(keys) and all(k in got and float(got[k]) == float(recorded[k]) for k in keys)

    def in_bounds(rounds: Mapping[str, int]) -> bool:
        return all(bounds[k][0] <= rounds[k] <= bounds[k][1] or (rounds[k] >= r_max and bounds[k][1] >= r_max) for k in keys)

    if r_max <= 0:
        zero = {k: 0 for k in keys}
        return (zero, "") if exact(zero) else (None, "recorded weights differ from the sealed caps")
    step = (1.0 - gp.young_initial_weight) / float(r_max)

    def count_for(ratio: float) -> int:
        if ratio >= 1.0 - 1e-9:
            return r_max
        return int(min(r_max, max(0, round((ratio - gp.young_initial_weight) / step))))

    ratios = {k: (float(recorded[k]) / float(base[k]) if float(base[k]) > 0.0 else 0.0) for k in keys}
    n = len(keys)
    # which identities the per-identity cap may bind: none, or all at the highest recorded weight
    capped_sets: list[list[str]] = [[]]
    share = float(gp.max_weight_share)
    if n >= _GUARD_SHARE_MIN_COHORT and 0.0 < share < 1.0:
        cap = max(share, 1.0 / n)
        top = max(float(recorded[k]) for k in keys)
        at_top = [k for k in keys if float(recorded[k]) == top]
        if cap < 1.0 - 1e-12 and len(at_top) < n and len(at_top) * cap < 1.0 - 1e-12:
            capped_sets.append(at_top)
    found_out_of_bounds = False
    seen: set[tuple[int, ...]] = set()
    budget = 400_000                                   # forward evaluations; never reached by a sealed rule
    for capped in capped_sets:
        free = [k for k in keys if k not in capped]
        below = [k for k in free if ratios[k] < 1.0 - 1e-9]
        commons = [1.0]                                # the cap on all new identities does not bind
        if below:
            ref = max(below, key=lambda k: ratios[k])
            for n_ref in range(r_max):                 # it binds: one common factor below 1
                common = ratios[ref] / gp.ramp_scale(n_ref)
                if 0.0 < common < 1.0 - 1e-12:
                    commons.append(common)
        ranges = [range(min(int(bounds[k][0]), r_max), min(int(bounds[k][1]), r_max) + 1) for k in capped]
        for common in commons:
            seed = {k: (r_max if ratios[k] >= 1.0 - 1e-9 else count_for(ratios[k] / common)) for k in free}
            for combo in itertools.product(*ranges):
                cand = dict(seed)
                cand.update(zip(capped, combo))
                sig = tuple(cand[k] for k in keys)
                if sig in seen:
                    continue
                seen.add(sig)
                budget -= 1
                if budget < 0:
                    return None, "the search for ramp positions ran out of its budget"
                if exact(cand):
                    if in_bounds(cand):
                        return cand, ""
                    found_out_of_bounds = True
    if found_out_of_bounds:
        return None, "the recorded weights need a ramp position outside what the record chain allows"
    return None, "no ramp position under the sealed ramp and caps gives the recorded weights"


def _guard_sketch(pos: np.ndarray, vals: np.ndarray, numel: int, dim: int) -> np.ndarray:
    """Signed bucket fold of a sparse vector into `dim` slots (the vector itself when it fits)."""
    p = np.asarray(pos, dtype=np.int64).reshape(-1)
    v = np.asarray(vals, dtype=np.float32).reshape(-1)
    if numel <= dim:
        out = np.zeros(numel, dtype=np.float32)
        if p.size:
            np.add.at(out, p, v)
        return out
    u = p.astype(np.uint64)
    h = (u * np.uint64(_GUARD_MIX_1)) ^ (u >> np.uint64(16))
    h = (h * np.uint64(_GUARD_MIX_2)) ^ (h >> np.uint64(31))
    slot = (h & np.uint64(dim - 1)).astype(np.int64)
    sign = np.where((h >> np.uint64(63)) == 0, np.float32(1.0), np.float32(-1.0))
    out = np.zeros(dim, dtype=np.float32)
    if slot.size:
        np.add.at(out, slot, v * sign)
    return out


_GUARD_DUP_SKETCH_DIM = 256
_GUARD_DUP_COPY_SCALE = 0.05


def _guard_duplicate_scales(
    contents: Sequence[tuple[np.ndarray, np.ndarray]], numel: int, gp: IndependentGuardPolicy,
) -> tuple[list[float | None], list[list[int]]]:
    """The duplicate screen of one cohort (offers of distinct identities, cohort order).

    Returns (scale per offer with None = refused, groups of byte-identical offers). Offers whose
    256-slot signed folds point the same way (cosine at or above the sealed threshold) are joined
    into clusters; a cluster larger than the sealed size has every member's weight divided by the
    cluster size (or refused, or only flagged, as sealed). Within a group of byte-identical offers
    the first one the home received keeps its weight and each later copy is scaled to 0.05: which
    one was first is the home's arrival order and is in no record, so the scales returned here
    treat NO member as a copy and the caller tries each member of a group as the first."""
    k = len(contents)
    scales: list[float | None] = [1.0] * k
    if not gp.duplicate_guard_enabled or k == 0:
        return scales, []
    by_content: dict[bytes, list[int]] = {}
    for i, (pos, vals) in enumerate(contents):
        key = np.ascontiguousarray(pos, dtype=np.int64).tobytes() + b"\x00" + np.ascontiguousarray(vals, dtype=np.float32).tobytes()
        by_content.setdefault(hashlib.blake2b(key, digest_size=16).digest(), []).append(i)
    groups = [g for g in by_content.values() if len(g) > 1]
    if k < 2:
        return scales, groups
    dim = min(int(numel), _GUARD_DUP_SKETCH_DIM)
    sk = np.stack([_guard_sketch(pos, vals, int(numel), dim) for pos, vals in contents], axis=0).astype(np.float64)
    norms = np.linalg.norm(sk, axis=1)
    nz = norms > 1e-12
    unit = np.zeros_like(sk)
    unit[nz] = sk[nz] / norms[nz, None]
    gram = _fixed_gram(unit)
    parent = list(range(k))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(k):
        if not nz[i]:
            continue
        for j in (np.nonzero(gram[i, i + 1:] >= gp.near_dup_cosine)[0] + (i + 1)):
            if nz[j]:
                ra, rb = find(i), find(int(j))
                if ra != rb:
                    parent[rb] = ra
    clusters: dict[int, list[int]] = {}
    for i in range(k):
        clusters.setdefault(find(i), []).append(i)
    for members in clusters.values():
        if len(members) > gp.near_dup_max_cluster_size:
            for i in members:
                if gp.near_dup_action == "reject_cluster":
                    scales[i] = None
                elif gp.near_dup_action == "downweight_cluster":
                    scales[i] = min(1.0, 1.0 / float(len(members)))
    return scales, groups


def _guard_direction_scales(
    mat: np.ndarray, gp: IndependentGuardPolicy, info: dict[str, Any] | None = None,
) -> list[float | None]:
    """Per offer: the weight multiplier of the direction screen (None = refused). Offers are
    compared, as unit vectors, with the geometric median of the cohort. `info`, when given, is
    filled with how the screen went (which branch, the centre's length, how many were flagged)."""
    k = int(mat.shape[0])
    ones: list[float | None] = [1.0] * k
    if info is None:
        info = {}
    info.update({"k": k, "branch": "too_few"})
    if not gp.direction_guard_enabled or k < gp.direction_min_cohort:
        return ones
    m64 = mat.astype(np.float64)
    norms = np.linalg.norm(m64, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-12)
    n_valid = int(np.sum(valid))
    if n_valid < gp.direction_min_cohort:
        return ones
    unit = np.zeros_like(mat, dtype=np.float32)
    unit[valid] = (m64[valid] / norms[valid, None]).astype(np.float32)
    u64 = unit[valid].astype(np.float64)
    centre = np.mean(u64, axis=0)
    if _f64_norm(centre) < 1e-6:
        gram = np.clip(_fixed_gram(u64), -1.0, 1.0)
        dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * gram))
        centre = unit[valid][int(np.argmin(np.sum(dist, axis=1)))].astype(np.float64).copy()
    for _ in range(12):
        d = np.linalg.norm(u64 - centre[None, :], axis=1)
        w = 1.0 / np.maximum(d, 1e-6)
        w_sum = float(sum(float(v) for v in w))
        if w_sum <= 0.0:
            break
        nxt = _fixed_weighted_rows(w, u64) / w_sum
        moved = _f64_norm(nxt - centre)
        centre = nxt
        if moved < 1e-5:
            break
    centre = centre.astype(np.float32)
    centre_norm = _f64_norm(centre)
    info.update({"centre": round(centre_norm, 9), "floor": max(_GUARD_COHERENCE_FLOOR, gp.direction_min_coherence), "branch": "centre_too_short"})
    if not math.isfinite(centre_norm) or centre_norm < max(_GUARD_COHERENCE_FLOOR, gp.direction_min_coherence):
        return ones
    c_unit = (centre.astype(np.float64) / centre_norm).astype(np.float32)
    c_nz = np.abs(c_unit) > 1e-9
    c_sign = np.sign(c_unit)
    min_cos = gp.direction_min_cosine - gp.direction_mac_numeric_tol
    min_sign = max(0.0, gp.direction_min_sign_agree - gp.direction_mac_numeric_tol)
    floor = min(1.0, max(0.01, gp.direction_min_weight_scale))
    seen: dict[int, tuple[float, float, bool, bool]] = {}
    flagged = 0
    for i in range(k):
        if not valid[i]:
            continue
        u = unit[i]
        cos = _f64_dot(u, c_unit)
        overlap = c_nz & (np.abs(u) > 1e-9)
        n_ov = int(np.sum(overlap))
        agree = float(np.mean(np.sign(u[overlap]) == c_sign[overlap])) if n_ov >= 16 else 1.0
        bad_cos = (not math.isfinite(cos)) or cos < min_cos
        bad = bad_cos or (n_ov >= 16 and agree < min_sign)
        flagged += 1 if bad else 0
        seen[i] = (cos, agree, bad, bad_cos)
    info.update({"flagged": flagged, "valid": n_valid, "branch": "half_or_more_flagged"})
    if flagged * 2 >= n_valid:
        return ones
    info["branch"] = "screened"
    out: list[float | None] = []
    for i in range(k):
        if i not in seen:
            out.append(1.0)
            continue
        cos, agree, bad, bad_cos = seen[i]
        if not math.isfinite(cos):
            out.append(None)
        elif not bad:
            out.append(1.0)
        elif gp.direction_hard_reject:
            out.append(None)
        elif bad_cos:
            out.append(max(floor, 1.0 - (1.0 - floor) * min(1.0, max(0.0, (min_cos - cos) / 0.25))))
        else:
            out.append(max(floor, 1.0 - (1.0 - floor) * min(1.0, max(0.0, (min_sign - agree) / max(min_sign, 1e-6)))))
    return out


class _GuardNormBaseline:
    """Running norm baseline of one (fragment, class): the bound above which an offer is clipped
    or refused. It starts at the sealed prior and follows the per-round median of accepted norms,
    at most `norm_max_step_ratio` up and a halving down per round."""

    def __init__(self, gp: IndependentGuardPolicy, prior: float) -> None:
        self.gp = gp
        self.sealed_prior = float(prior)
        self.anchor: float | None = None
        self.hist: list[float] = []
        self.maxlen = max(4, int(gp.norm_mad_window))
        self.not_modelled = ""
        self.consecutive_all_refused = 0

    def _prior(self) -> float:
        return float(self.anchor) if (self.anchor is not None and self.anchor > 0.0) else self.sealed_prior

    def _shift_cap(self) -> float:
        """Highest median a fleet-wide shift may move the baseline to: the hard ceiling, and with
        a sealed prior never above that prior times the sealed drift (the guards' rule; sealed
        stage boundaries are not modelled here)."""
        cap = float(self.gp.max_g_norm)
        if self.sealed_prior > 0.0:
            cap = min(cap, self.sealed_prior * max(1.0, self.gp.norm_prior_max_drift))
        return cap

    def _baseline_cap(self, prior: float) -> float:
        cap = float(prior) * max(1.0, self.gp.norm_prior_max_drift)
        if self.sealed_prior > 0.0:
            cap = min(cap, self.sealed_prior * max(1.0, self.gp.norm_prior_max_drift))
        return cap

    def _stats(self, vals: Sequence[float]) -> tuple[float, float]:
        arr = np.asarray([v for v in vals if math.isfinite(v) and v >= 0.0], dtype=np.float64)
        if arr.size == 0:
            return self.gp.norm_floor, self.gp.norm_floor
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) * _GUARD_MAD_TO_STD
        return max(med, self.gp.norm_floor), max(mad, self.gp.norm_floor)

    def snapshot(self) -> tuple[bool, float, float]:
        gp = self.gp
        n = len(self.hist)
        prior = self._prior()
        if not (prior > 0.0 or (n >= gp.norm_warmup_rounds and n > 0)):
            return False, 0.0, 0.0
        if n == 0 and prior > 0.0:
            med = max(prior, gp.norm_floor)
            return True, med, max(0.25 * med, gp.norm_floor)
        vals = list(self.hist)
        if prior > 0.0 and n < gp.norm_warmup_rounds:
            if not vals or float(np.median(np.asarray(vals, dtype=np.float64))) >= prior:
                vals = [prior] * max(1, gp.norm_warmup_rounds - n) + vals
        med, mad = self._stats(vals)
        if prior > 0.0:
            med = min(med, self._baseline_cap(prior))
        return True, med, mad

    def _judge(self, norm: float, med: float, mad: float) -> tuple[bool, float]:
        gp = self.gp
        if not (math.isfinite(norm) and norm >= 0.0):
            return False, 1.0
        clip_b = gp.norm_clip_mult * med
        if norm > max(med + gp.norm_reject_mad_mult * mad, gp.norm_hard_mult * med):
            return False, 1.0
        if norm > clip_b and norm > 0.0:
            return True, clip_b / norm
        return True, 1.0

    def screen(self, norms: Sequence[float]) -> tuple[list[tuple[bool, float]], float]:
        """Per offer (kept, clip scale), and the new median when the whole fleet moved at once."""
        gp = self.gp
        if not gp.norm_guard_enabled:
            return [(True, 1.0) for _ in norms], 0.0
        finite = [float(v) for v in norms if math.isfinite(float(v)) and float(v) >= 0.0]
        warmed, med, mad = self.snapshot()
        if not warmed:
            if len(finite) < 3:
                return [((math.isfinite(float(v)) and float(v) >= 0.0), 1.0) for v in norms], 0.0
            med, mad = self._stats(finite)
        out = [self._judge(float(v), med, mad) for v in norms]
        if warmed and len(finite) >= 4:
            refused = [
                float(v) for v, (ok, _s) in zip(norms, out)
                if (not ok) and math.isfinite(float(v)) and float(v) >= 0.0 and float(v) <= gp.max_g_norm
            ]
            if len(refused) >= 4 and (len(refused) / float(len(finite))) >= 0.75:
                arr = np.asarray(refused, dtype=np.float64)
                cand = float(np.median(arr))
                spread = (float(np.percentile(arr, 75)) - float(np.percentile(arr, 25))) / max(cand, 1e-12)
                if spread <= 1.5 and 0.0 < cand <= self._shift_cap():
                    new_med, new_mad = self._stats(refused)
                    return [self._judge(float(v), new_med, new_mad) for v in norms], new_med
        return out, 0.0

    def all_refused(self, norms: Sequence[float]) -> None:
        """A committed round in which every offer was refused for its norm: after the sealed number of
        such rounds in a row the bound is set to the cohort's median (within the prior's drift)."""
        gp = self.gp
        vals = [float(v) for v in norms if math.isfinite(float(v)) and float(v) > 0.0]
        if len(vals) < 2:
            return
        self.consecutive_all_refused += 1
        if self.consecutive_all_refused < max(1, gp.norm_all_reject_recovery_rounds):
            return
        self.consecutive_all_refused = 0
        cand = min(float(np.median(np.asarray(vals, dtype=np.float64))), gp.max_g_norm)
        if self.sealed_prior > 0.0:
            cand = min(cand, self.sealed_prior * max(1.0, gp.norm_prior_max_drift))
        self.hist = [cand] * max(3, gp.norm_warmup_rounds)

    def commit(self, accepted_norms: Sequence[float], shifted_median: float) -> None:
        """What a committed UPDATE round leaves behind."""
        gp = self.gp
        if shifted_median:
            nm = min(max(float(shifted_median), gp.norm_floor), self._shift_cap())
            self.hist = [nm] * max(3, gp.norm_warmup_rounds)
            self.anchor = nm
            self.consecutive_all_refused = 0
        vals = [float(v) for v in accepted_norms if math.isfinite(float(v)) and float(v) > 0.0]
        if not vals:
            return
        self.consecutive_all_refused = 0
        raw_med = float(np.median(np.asarray(vals, dtype=np.float64)))
        warmed, med, _mad = self.snapshot()
        prior = self._prior()
        up = max(1.0, gp.norm_max_step_ratio)
        down = max(up, _GUARD_MAX_DOWN_STEP)
        if warmed and med > 0.0:
            if len(vals) < 3:
                round_med = med
            else:
                last = float(self.hist[-1]) if self.hist else med
                round_med = min(max(raw_med, min(last, med) / down), med * up)
        elif prior > 0.0:
            round_med = min(max(raw_med, prior / down), prior * up) if len(vals) >= 3 else prior
        elif self.hist:
            prev, _ = self._stats(self.hist)
            round_med = min(raw_med, prev) if len(vals) < 3 else min(max(raw_med, prev / up), prev * up)
        else:
            round_med = raw_med
        if prior > 0.0:
            round_med = min(round_med, self._baseline_cap(prior))
        self.hist.append(round_med)
        if len(self.hist) > self.maxlen:
            del self.hist[: len(self.hist) - self.maxlen]


def _guard_router_mean(
    pub_f32: np.ndarray, snapshots: Sequence[np.ndarray], baseline: _GuardNormBaseline, gp: IndependentGuardPolicy,
) -> tuple[np.ndarray | None, list[bool], list[float], float]:
    """Guarded router average: each snapshot is taken as a displacement from the published value,
    clipped at the running bound, weighted by direction agreement, clipped again at three cohort
    medians and averaged. Returns (new value or None when nothing is kept, kept flags, the norms
    to commit, the fleet-shift median)."""
    disps = [np.asarray(s, dtype=np.float32) - pub_f32 for s in snapshots]
    norms = [_f64_norm(d) for d in disps]
    verdicts, shifted = baseline.screen(norms)
    kept = [i for i, (ok, _s) in enumerate(verdicts) if ok]
    clip = {i: float(verdicts[i][1]) for i in kept}
    scale = {i: 1.0 for i in kept}
    if len(kept) >= gp.direction_min_cohort and gp.direction_guard_enabled:
        d = int(disps[kept[0]].size)
        if d <= _GUARD_SKETCH_DIM:
            mat = np.stack([disps[i].reshape(-1) for i in kept], axis=0)
        else:
            idx = np.arange(d, dtype=np.int64)
            mat = np.stack([_guard_sketch(idx, disps[i].reshape(-1), d, _GUARD_SKETCH_DIM) for i in kept], axis=0)
        still = []
        for i, sc in zip(kept, _guard_direction_scales(mat, gp)):
            if sc is None:
                continue
            scale[i] *= float(sc)
            still.append(i)
        kept = still
    flags = [i in set(kept) for i in range(len(snapshots))]
    if not kept:
        return None, flags, [], 0.0
    arr = np.stack([disps[i] * clip[i] for i in kept], axis=0).astype(np.float32, copy=False)
    w = np.asarray([scale[i] for i in kept], dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        mean = np.zeros(arr.shape[1], dtype=np.float32)
    else:
        a64 = arr.astype(np.float64)
        row_norm = np.linalg.norm(a64, axis=1)
        second = np.ones_like(row_norm, dtype=np.float64)
        if gp.aggregation_mode == "norm_clipped_mean" and row_norm.size >= 3:
            pos = row_norm[np.isfinite(row_norm) & (row_norm > 0.0)]
            if pos.size >= 3:
                cap = gp.norm_clip_mult * max(float(np.median(pos)), gp.norm_floor)
                second = np.where(row_norm > cap, cap / np.maximum(row_norm, 1e-12), 1.0)
        mean = _fixed_weighted_rows((w * second) / w_sum, a64).astype(np.float32)
    return pub_f32 + mean, flags, [norms[i] * clip[i] for i in kept], shifted


# Reasons of a guard refusal this checker recomputes from the offers of the round and the record chain.
_GUARD_RECOMPUTED_REASONS = frozenset({
    "guard_nonfinite", "guard_elem_abs", "guard_norm_outlier", "guard_replay_dup", "guard_exact_dup",
    "guard_near_dup_cluster", "guard_direction", "guard_zero_weight",
})
# Recomputed only when the data authority's completed-grant records are given to the checker.
_GUARD_GRANT_REASONS = frozenset({
    "guard_grant_reused", "guard_grant_owner_mismatch", "guard_grant_not_completed", "guard_unverified_work",
})
# Refusals inside the merge that depend on state no checker can rebuild from the offers and the record
# chain: the reputation ledger (wall clock windows, strikes from refusals that are in no record), the
# availability and retention of the grant store at the moment of the round, the reference machine.
_GUARD_UNVERIFIABLE_PREFIXES = ("guard_quarantined", "guard_retry_", "guard_loss_probe", "guard_layer")
# The weight factors the reputation ledger can leave on an offer that is still merged (throttle 0.5,
# probation 0.25, applied at intake and again in the merge).
_GUARD_REPUTATION_FACTORS = (0.5, 0.25, 0.125, 0.0625)
# The reputation ledger's factor (1, 0.5 or 0.25) acts when an offer arrives and again in the merge. For the
# product seen in a merged weight: the factors the first of the two may have been.
_GUARD_INTAKE_FACTORS_FOR = {1.0: (1.0,), 0.5: (1.0, 0.5), 0.25: (1.0, 0.5, 0.25), 0.125: (0.5, 0.25), 0.0625: (0.25,)}


def guard_reason_of(disposition: Any) -> str:
    d = str(disposition)
    return d.split("rejected:", 1)[1] if d.startswith("rejected:") else ""


def guard_reason_is_cohort_stage(reason: str) -> bool:
    """Whether a recorded refusal was decided inside the merge of the round (the offer was admitted and is
    part of the cohort the guards screened), as far as its reason says."""
    return (reason in _GUARD_RECOMPUTED_REASONS or reason in _GUARD_GRANT_REASONS
            or reason.startswith(("guard_quarantined", "guard_loss_probe")) or reason.startswith("guard_retry_grant"))


# Refusals the home's rule does NOT count against an identity (mesh/guards/engine.py record_refusal,
# record_commit, observe_replayed_record): the store was unavailable, or the identity was already out.
_GUARD_UNCOUNTED_PREFIXES = ("guard_retry_", "guard_quarantined")
# Refusals without the guard prefix that the home's rule counts when the offer arrives.
_GUARD_COUNTED_PLAIN = frozenset({"nonfinite", "bounds", "malformed", "auth_failed"})
# Refusals decided when the offer arrives that this checker recomputes from the offer's own numbers.
_GUARD_INTAKE_RECOMPUTED = frozenset({"guard_physical_norm", "guard_g_norm", "guard_e_norm_ratio"})
# Of those, the ones whose bound is a sealed number and the offer's own signed norms alone: recomputed
# whatever else is sealed. (With grant scope the steps behind the physical bound are the data authority's.)
_GUARD_INTAKE_RECOMPUTED_ALWAYS = frozenset({"guard_g_norm", "guard_e_norm_ratio"})
# Retry refusals whose cause is in the offer or in the data authority's records given to the checker.
_GUARD_RETRY_RECOMPUTED = frozenset({"guard_retry_grant_id_missing", "guard_retry_grant_record_absent"})


# Refusals decided when the offer arrives whose cause can be in the offer's own bytes. Such a row is VERIFIED
# when the home's own arrival checks, run here on the bytes the relays hold, refuse the offer for that reason
# (`guard_intake_refusal_reproduced`): it is then the sender's own doing, provably. A row that is not
# reproduced stays unverified (the home also refuses for these reasons on grounds that are in no record:
# the density the schedule expected, the bound from the data authority's steps); it is never a divergence.
_GUARD_INTAKE_REPRODUCIBLE = frozenset({
    "guard_csrc_decode", "guard_csrc_debt_decode", "guard_codec_range", "guard_sparsity", "guard_payload_norm",
    "guard_g_norm_inconsistent", "guard_debt_norm", "guard_tokens_exceeded",
})


def guard_intake_refusal_reproduced(update_guards: Mapping[str, Any] | None, kind: str, offer: Mapping[str, Any]) -> bool:
    """Whether the home's own arrival checks (mesh/guards/intake.py, the same functions, with nothing but
    the sealed policy and the offer as the relays hold it) refuse this offer for `kind` in some lane.
    `offer`: `c_tokens` and `lanes`: class -> `fresh`, `debt` bytes, `g_norm`, `e_norm`. Anything that
    cannot be decided from that (a missing library, an offer without bytes) is False."""
    if kind not in _GUARD_INTAKE_REPRODUCIBLE or not isinstance(offer, Mapping):
        return False
    try:
        from mesh.control.update_guards import UpdateGuardsPolicy
        from mesh.guards.intake import _check_csrc_packet_values_and_sparsity as _packet_check
        from mesh.runtime.backbone import csrda_wire as _csrda_wire

        pol = UpdateGuardsPolicy.from_sealed(update_guards)
    except Exception:  # noqa: BLE001 - a checker without the home's libraries verifies nothing here
        return False
    if pol is None:
        return False
    found: set[str] = set()
    if int(pol.max_tokens_per_round_cap) > 0 and int(offer.get("c_tokens", 0) or 0) > int(pol.max_tokens_per_round_cap):
        found.add("guard_tokens_exceeded")
    for cls_name, lane in (offer.get("lanes") or {}).items():
        if str(cls_name) not in (_CLS_RDA, _CLS_AVG) or not isinstance(lane, Mapping):
            continue
        g0 = float(lane.get("g_norm", 0.0) or 0.0)
        unit = str(cls_name) == _CLS_RDA
        for which, raw in (("fresh", lane.get("fresh")), ("debt", lane.get("debt"))):
            if not raw:
                continue
            try:
                contrib = _csrda_wire.decode_contribution(bytes(raw))
            except Exception:  # noqa: BLE001 - the home refuses a packet it cannot decode
                found.add("guard_csrc_decode" if which == "fresh" else "guard_csrc_debt_decode")
                continue
            try:
                ok, why, eff_norm, _m_abs = _packet_check(
                    contrib, view=None, policy=pol, expected_density=None,
                    scale_mult=(g0 if (unit and which == "fresh") else 1.0), is_debt=(which == "debt"))
            except Exception:  # noqa: BLE001
                continue
            if not ok:
                found.add(guard_reason_kind(why))
            elif which == "debt":
                if eff_norm > float(pol.max_g_norm):
                    found.add("guard_debt_norm")
            elif not unit and eff_norm > float(pol.max_g_norm):
                found.add("guard_payload_norm")
            elif unit and g0 > 0.0 and eff_norm / max(g0, 1e-12) > float(pol.g_norm_consistency):
                found.add("guard_g_norm_inconsistent")
    return kind in found


def guard_reason_kind(disposition_or_reason: Any) -> str:
    """The refusal's reason without its detail (`guard_physical_norm:3>1` -> `guard_physical_norm`)."""
    d = str(disposition_or_reason)
    if d.startswith("rejected:"):
        d = d.split("rejected:", 1)[1]
    return d.split(":", 1)[0]


def guard_refusal_is_counted(reason: str) -> bool:
    """Whether the home's reputation rule counts a recorded refusal with this reason against its sender."""
    kind = guard_reason_kind(reason)
    if kind.startswith(_GUARD_UNCOUNTED_PREFIXES):
        return False
    return kind.startswith("guard_") or kind in _GUARD_COUNTED_PLAIN


class GuardStandingLedger:
    """Every recorded refusal of every identity, as the record chain holds it, and what it supports.

    This is the judgement of records WITHOUT the recorded guard ledger (`update_guards.recorded_ledger`
    not sealed): there the home's reputation ledger (mesh/guards/reputation.py) reads the wall clock and
    depends on the order in which the home closed rounds of DIFFERENT fragments, and neither is in a
    record, so the ledger cannot be replayed to the home's value. What the records do decide, and this
    class answers:

      * which recorded refusals the home's rule counts (`guard_refusal_is_counted`);
      * which of those this checker VERIFIES from the offer and the record chain (the recomputed reasons:
        a fabricated one is reported where it is recomputed), and which it cannot (`unverified`);
      * the most STRIKES an identity can hold when a round of a fragment is merged. The home counts one
        strike per identity and round id, whatever the number of fragments (reputation.py, the per-round
        deduplication): a refusal inside a merge under the record's version, a refusal at arrival under
        the version the OFFER was built on. So: the distinct versions of the verified refusals inside
        merges, plus the verified refusals at arrival, each its own round unless the version its offer
        was built on is known (then that version, shared with every other refusal under it). Records the
        chain places after the round do not count (the same fragment's later versions; a refusal in the
        round's own record only if it was decided when the offer arrived).

    A consequence (a reduced weight, a quarantine refusal) is allowed only when the VERIFIED strikes alone
    reach the sealed number. Refusals this checker cannot verify never unlock one."""

    def __init__(self, gp: "IndependentGuardPolicy", *, verified_grant_reasons: bool = False,
                 replayed_fragments: Any = None, router_fragments: Any = ()) -> None:
        self.gp = gp
        self._grant = bool(verified_grant_reasons)
        self._replayed = None if replayed_fragments is None else {int(f) for f in replayed_fragments}
        self._router = {int(f) for f in router_fragments}
        # node -> (fragment, version, kind, verified, at arrival, the round id the home counted it under)
        self._rows: dict[int, list[tuple[int, int, str, bool, bool, Any]]] = {}
        self._seen_rows: dict[int, int] = {}
        self._uncounted_unverified: dict[int, dict[str, int]] = {}
        self._row_serial = 0
        self.reproduced = 0
        self.legacy_counts: Mapping[int, int] | None = None

    @classmethod
    def from_counts(cls, gp: "IndependentGuardPolicy", counts: Mapping[int, int]) -> "GuardStandingLedger":
        """A ledger from plain counts per identity (callers that hold no record rows): every count is taken
        as verified refusals in distinct rounds that precede every round."""
        out = cls(gp)
        out.legacy_counts = {int(k): int(v) for k, v in counts.items()}
        return out

    def is_verified_kind(self, kind: str, fragment_id: int) -> bool:
        if self._replayed is not None and int(fragment_id) not in self._replayed:
            return False                      # nothing of a fragment this checker does not replay is recomputed
        if int(fragment_id) in self._router:
            return kind in _GUARD_RECOMPUTED_REASONS   # a router snapshot: kept or refused is recomputed, nothing else
        # with grant records the steps an offer may claim come from the data authority: the PHYSICAL bound
        # on its norm at arrival is then not recomputed here. The sealed ceilings on the offer's own signed
        # norms are recomputed whatever else is sealed: an oversized offer is its sender's doing, provably.
        return (kind in _GUARD_RECOMPUTED_REASONS or kind in _GUARD_INTAKE_RECOMPUTED_ALWAYS
                or (kind in _GUARD_INTAKE_RECOMPUTED and not self._grant)
                or (self._grant and kind in _GUARD_GRANT_REASONS))

    def note_row(self, fragment_id: int, version: int, node_id: int, disposition: Any, *,
                 offer_version: int | None = None, reproduced: bool = False) -> None:
        """One contributor row of a record (accepted or refused). `offer_version`: the version the refused
        offer was built on, when the caller knows it (the relay's acknowledgement names it). `reproduced`:
        the caller ran the home's own arrival checks on the offer's bytes and they refuse it for this
        reason (`guard_intake_refusal_reproduced`): the row is verified."""
        nid = int(node_id)
        self._seen_rows[nid] = self._seen_rows.get(nid, 0) + 1
        d = str(disposition)
        if not d.startswith("rejected:"):
            return
        kind = guard_reason_kind(d)
        if not guard_refusal_is_counted(kind):
            if kind.startswith("guard_retry_") and not (self._grant and kind in _GUARD_RETRY_RECOMPUTED):
                per_k = self._uncounted_unverified.setdefault(nid, {})
                per_k[kind] = per_k.get(kind, 0) + 1
            return
        at_arrival = not guard_reason_is_cohort_stage(kind)
        if not at_arrival:
            round_key: Any = int(version)
        elif offer_version is not None:
            round_key = int(offer_version)
        else:
            self._row_serial += 1
            round_key = ("row", self._row_serial)      # its own round: the home may have counted it as one
        verified = self.is_verified_kind(kind, int(fragment_id)) or (bool(reproduced) and at_arrival)
        self.reproduced += int(bool(reproduced) and at_arrival)
        self._rows.setdefault(nid, []).append((int(fragment_id), int(version), kind, verified, at_arrival, round_key))

    def support(self, node_id: int, fragment_id: int, version: int, *, verified_only: bool = True) -> tuple[int, int]:
        """(strikes, distinct rounds among them: the same number) the identity can hold by the home's rule
        when `version` of `fragment_id` is merged: one per round id, from the counted refusals that the
        record chain does not place after that merge."""
        if self.legacy_counts is not None:
            n = int(self.legacy_counts.get(int(node_id), 0))
            return n, n
        rounds = set()
        for f, v, _kind, verified, at_arrival, round_key in self._rows.get(int(node_id), ()):
            if verified_only and not verified:
                continue
            if f == int(fragment_id) and (v > int(version) or (v == int(version) and not at_arrival)):
                continue
            rounds.add(round_key)
        return len(rounds), len(rounds)

    def can_throttle(self, node_id: int, fragment_id: int, version: int) -> bool:
        if not self.gp.reputation_enabled:
            return False
        return self.support(node_id, fragment_id, version)[0] >= max(2, int(self.gp.throttle_after_rejections))

    def can_quarantine(self, node_id: int, fragment_id: int, version: int) -> bool:
        if not self.gp.reputation_enabled:
            return False
        n, rounds = self.support(node_id, fragment_id, version)
        return n >= max(2, int(self.gp.quarantine_after_rejections)) and rounds >= 2

    def allowed_factors(self, node_id: int, fragment_id: int, version: int) -> tuple[float, ...]:
        """The reputation factors the home's rule can hold for the identity at that merge: 1; a half once the
        verified strikes reach the throttle number; a quarter (the return from a quarantine) once they reach
        the quarantine number."""
        out = [1.0]
        if self.can_throttle(node_id, fragment_id, version):
            out.append(0.5)
        if self.can_quarantine(node_id, fragment_id, version):
            out.append(0.25)
        return tuple(out)

    # Refusals the home's rule does not count and this checker cannot verify (a retry refusal: the grant
    # store was unavailable, a citation was too old): by default at most this many of one identity, or this
    # share of its rows, whichever is MORE. A home that refuses an identity's offers this way costs it
    # every one of them, unseen in its standing.
    DEFAULT_MAX_UNCOUNTED = 8
    DEFAULT_MAX_UNCOUNTED_SHARE = 0.25

    def judge_unverified(self, max_counted: int | None, max_rate: float | None,
                         max_uncounted: int | None = None) -> tuple[dict[str, Any], list[tuple[int, str, str]]]:
        """(the summary with the limits used, [(node id, expected, actual)] of every identity over a limit).
        Default limit on counted refusals: one fewer than the sealed number that reduces a weight. Default
        limit on refusals the home's rule does not count (`max_uncounted`, a number of rows; a negative
        number: no limit): `DEFAULT_MAX_UNCOUNTED` or `DEFAULT_MAX_UNCOUNTED_SHARE` of the identity's rows,
        whichever is more."""
        out = self.summary()
        limit_n = max(0, max(2, int(self.gp.throttle_after_rejections)) - 1) if max_counted is None else int(max_counted)
        out["limit_counted_per_identity"] = limit_n
        out["limit_not_counted_per_identity"] = (
            f"{self.DEFAULT_MAX_UNCOUNTED} or {self.DEFAULT_MAX_UNCOUNTED_SHARE} of its rows, whichever is more"
            if max_uncounted is None else int(max_uncounted))
        out["limit_rate"] = max_rate
        out["reference_strikes_sealed"] = bool(self.gp.reference_strikes_sealed)
        out["refusals_at_arrival_reproduced_from_the_offer_bytes"] = int(self.reproduced)
        over: list[tuple[int, str, str]] = []
        for nid_s, row_s in out["contributors"].items():
            over_n = int(row_s["counted_by_the_home_rule"]) > limit_n
            over_r = max_rate is not None and int(row_s["rows"]) >= 8 and float(row_s["rate"]) > float(max_rate)
            if max_uncounted is None:
                limit_u = max(float(self.DEFAULT_MAX_UNCOUNTED), self.DEFAULT_MAX_UNCOUNTED_SHARE * float(row_s["rows"]))
            else:
                limit_u = float("inf") if int(max_uncounted) < 0 else float(max_uncounted)
            over_u = float(row_s["not_counted"]) > limit_u
            if over_n or over_r or over_u:
                over.append((int(nid_s),
                             f"at most {limit_n} refusals of one identity that the home's rule counts and no checker can verify"
                             f", at most {limit_u:g} that it does not count (retry refusals)"
                             + (f", and at most {max_rate} of its rows" if max_rate is not None else ""),
                             json.dumps(row_s, sort_keys=True)))
        return out, over

    def summary(self) -> dict[str, Any]:
        """Per identity with a refusal this checker did not verify: how many the home's rule counts, how many
        it does not count (retry refusals whose cause is in no record), its rows in the chain and the rate."""
        per: dict[str, dict[str, Any]] = {}
        for nid in sorted(set(self._rows) | set(self._uncounted_unverified)):
            counted = sum(1 for r in self._rows.get(nid, ()) if not r[3])
            unc_kinds = dict(sorted((self._uncounted_unverified.get(nid) or {}).items()))
            uncounted = int(sum(unc_kinds.values()))
            if counted or uncounted:
                rows = max(1, int(self._seen_rows.get(nid, 0)))
                kinds: dict[str, int] = {}
                for r in self._rows.get(nid, ()):
                    if not r[3]:
                        kinds[r[2]] = kinds.get(r[2], 0) + 1
                per[str(nid)] = {"counted_by_the_home_rule": counted, "not_counted": uncounted, "rows": rows,
                                 "rate": round((counted + uncounted) / rows, 6), "kinds": dict(sorted(kinds.items())),
                                 **({"not_counted_kinds": unc_kinds} if unc_kinds else {})}
        return {
            "contributors": per,
            "refusals_accepted_unverified": sum(v["counted_by_the_home_rule"] + v["not_counted"] for v in per.values()),
            "highest_counted": max([v["counted_by_the_home_rule"] for v in per.values()] or [0]),
            "highest_rate": max([v["rate"] for v in per.values()] or [0.0]),
        }


def build_recorded_ledger_index(guard_policy: "IndependentGuardPolicy | None", update_guards: Mapping[str, Any] | None,
                                records_by_fragment: Mapping[int, Sequence[Any]], fragment_ids: Sequence[int],
                                record_proofs: Mapping[str, Mapping[str, Any]] | None, fail: Any) -> Any:
    """Sealed `update_guards.recorded_ledger`: every record of the run indexed for the ledger rule (None
    without the key: the records are then judged by `GuardStandingLedger` and the bounds). The stamps the
    chain does not allow are reported here; a reference machine strike named in a record of a run that
    seals no reference machine is one too. The rule itself is the home's: `mesh.guards.recorded_ledger`."""
    if guard_policy is None or not guard_policy.recorded_ledger:
        return None
    from mesh.control.update_guards import UpdateGuardsPolicy
    from mesh.guards.recorded_ledger import RecordedLedgerIndex

    index = RecordedLedgerIndex(UpdateGuardsPolicy.from_sealed(update_guards),
                                {int(f): list(records_by_fragment.get(f, ()) or ()) for f in fragment_ids})
    holder_of = {}
    for key, proof in (record_proofs or {}).items():
        try:
            f_s, v_s = str(key).split(":", 1)
            holder_of[(int(f_s), int(v_s))] = str(proof.get("holder_id", ""))
        except (ValueError, AttributeError):
            continue
    for g, u, kind, expected, actual in index.frontier_faults(holder_of or None):
        fail(OracleDivergence(kind=kind, fragment_id=int(g), version=int(u), expected=expected, actual=actual,
                              detail="the ledger time and frontier a record carries (update_guards.recorded_ledger)"))
    if index.reference and not guard_policy.reference_strikes_sealed:
        fail(OracleDivergence(
            kind="guard_reference_strike_without_a_reference_machine", fragment_id=-1, version=0,
            expected="no guard.ref.<node> in any record: the run seals no reference machine",
            actual=json.dumps(dict(sorted(index.reference.items())))))
    return index


class IndependentGrantBook:
    """The data authority's completed-grant records as the checker was given them, and the checker's own
    count of which grants earlier committed rounds of a fragment consumed (from the record chain)."""

    def __init__(self, records: Mapping[str, Mapping[str, Any]], participant_of_node: Mapping[int, str],
                 tokens_per_step: int) -> None:
        self.records = {str(k): dict(v) for k, v in records.items()}
        self.participant_of_node = {int(k): str(v) for k, v in participant_of_node.items()}
        self.tokens_per_step = max(1, int(tokens_per_step))
        self.consumed: set[tuple[str, int]] = set()

    def judge(self, node_id: int, fragment_id: int, grant_ids: Sequence[str], claimed_tokens: int,
              claimed_steps: int, cited: dict[str, str], offer_id: str) -> tuple[str, int, int, int]:
        """(refusal reason or "", authoritative tokens, authoritative steps, completion order)."""
        gids = tuple(str(g) for g in grant_ids if str(g))
        if not gids:
            return "guard_retry_grant_id_missing", 0, 0, 0
        who = self.participant_of_node.get(int(node_id), "")
        tokens, order = 0, 0
        for gid in gids:
            if (gid, int(fragment_id)) in self.consumed:
                return "guard_grant_reused", 0, 0, 0
            if cited.get(gid, str(offer_id)) != str(offer_id):
                # two offers of one round citing one grant: the first counts, decided inside the merge
                return "guard_grant_reused", -1, 0, 0
            rec = self.records.get(gid)
            if rec is None:
                return "guard_retry_grant_record_absent", 0, 0, 0
            if str(rec.get("participant_id", "")) != who:
                return "guard_grant_owner_mismatch", 0, 0, 0
            if not bool(rec.get("completed")) or int(rec.get("completed_tokens", 0)) <= 0:
                return "guard_grant_not_completed", 0, 0, 0
            tokens += int(rec["completed_tokens"])
            c_ord = int(rec.get("completion_order", 0) or 0)
            if c_ord > 0:
                order = c_ord if order == 0 else min(order, c_ord)
        steps = max(1, tokens // self.tokens_per_step)
        if int(claimed_tokens) <= 0 or int(claimed_tokens) > tokens or int(claimed_steps) > steps:
            return "guard_unverified_work", 0, 0, 0
        for gid in gids:
            cited[gid] = str(offer_id)
        return "", tokens, steps, order


def _guard_intake_refusal_holds(gp: "IndependentGuardPolicy", layout: SyntheticFragmentLayout, kind: str,
                                packets: Mapping[str, Any], c_steps: int) -> bool:
    """Whether the sealed rule refuses this offer when it arrives, for the two reasons recomputed here
    (mesh/guards/intake.py): the rda norm above the sealed ceiling (`guard_g_norm`), a norm above the
    physical bound safety * steps * inner learning rate * sqrt(values of the fragment) (`guard_physical_norm`)."""
    rda = packets.get(_CLS_RDA)
    g0 = float(rda[2]) if rda is not None else 0.0
    if kind == "guard_g_norm":
        return rda is not None and g0 > gp.max_g_norm
    if kind == "guard_e_norm_ratio":
        e0 = float(rda[3]) if rda is not None else 0.0
        return rda is not None and e0 > 0.0 and e0 / max(g0, 1e-6) > gp.max_e_norm_ratio
    if kind != "guard_physical_norm" or gp.physical_inner_lr <= 0.0:
        return False
    bound = max(float(gp.norm_floor), max(1.0, float(gp.physical_norm_safety)) * float(max(1, int(c_steps)))
                * float(gp.physical_inner_lr) * math.sqrt(float(max(1, int(layout.numel)))))
    if rda is not None and g0 > bound:
        return True
    for cls_name in (_CLS_RDA, _CLS_AVG):
        pkt = packets.get(cls_name)
        if pkt is None:
            continue
        _idx, vals, _d = _decode_csrc_to_sparse_coords(pkt[0], layout, cls_name)
        vals = np.asarray(vals, dtype=np.float32)
        if cls_name == _CLS_RDA:
            vals = (vals * np.float32(pkt[2])).astype(np.float32)
        if vals.size and _f64_norm(vals.astype(np.float64)) > bound:
            return True
    return False


def _guard_content_digest(idx: np.ndarray, vals: np.ndarray) -> bytes:
    key = np.ascontiguousarray(idx, dtype=np.int64).tobytes() + b"\x00" + np.ascontiguousarray(vals, dtype=np.float32).tobytes()
    return hashlib.blake2b(key, digest_size=16).digest()


def _guard_screen_class(
    *, gp: IndependentGuardPolicy, policy: "IndependentPolicy", layout: SyntheticFragmentLayout, cls_name: str,
    rows: Sequence[dict[str, Any]], baseline: _GuardNormBaseline, recent_digests: Mapping[bytes, int],
) -> dict[str, Any]:
    """One pass of the guards over one class of one cohort, from the offers alone: which offers are
    refused and why, each kept offer's clip scale and weight multiplier, and what the pass would commit."""
    radial = policy.effective_radial_target()
    numel = int(layout.numel)
    dim = min(numel, _GUARD_SKETCH_DIM)
    drops: dict[str, str] = {}
    zero: list[dict[str, Any]] = []
    live: list[dict[str, Any]] = []
    for row in rows:
        pkt = row["packets"].get(cls_name)
        if pkt is None:
            continue
        oid = str(row["offer_id"])
        fresh_b, _debt_b, g0, e0 = pkt
        idx, vals, _dens = _decode_csrc_to_sparse_coords(fresh_b, layout, cls_name)
        vals = np.asarray(vals, dtype=np.float32)
        raw_vals = vals
        if cls_name == _CLS_RDA:
            vals = (vals * np.float32(g0)).astype(np.float32)
        sent = _f64_norm(vals.astype(np.float64)) if vals.size else 0.0
        if not math.isfinite(sent):
            drops[oid] = "guard_nonfinite"
            continue
        if vals.size and float(np.max(np.abs(vals))) > gp.max_elem_abs:
            drops[oid] = "guard_elem_abs"
            continue
        if row.get("grant_refusal"):
            drops[oid] = str(row["grant_refusal"])
            continue
        it = {"row": row, "oid": oid, "idx": idx, "vals": vals, "raw": raw_vals, "sent": sent, "g0": float(g0), "e0": float(e0),
              "norm": float(g0) if (cls_name == _CLS_RDA and radial == "raw") else sent}
        (live if sent > 0.0 else zero).append(it)
    # refusals this checker takes from the record because their cause is not in the offers (reputation
    # quarantine, the reference machine): the guards take such an offer out before the norm screen
    kept = []
    for it in live:
        trusted = str(it["row"].get("trusted_refusal") or "")
        if trusted:
            drops[it["oid"]] = trusted
        else:
            kept.append(it)
    shifted = 0.0
    all_norm_refused: list[float] = []
    if kept:
        verdicts, shifted = baseline.screen([it["norm"] for it in kept])
        if all(not ok for ok, _s in verdicts):
            all_norm_refused = [it["norm"] for it in kept]
        still = []
        for it, (ok, scale) in zip(kept, verdicts):
            if not ok:
                drops[it["oid"]] = "guard_norm_outlier"
            else:
                it["clip"] = float(scale)
                still.append(it)
        kept = still
    dup_groups: list[list[str]] = []
    if kept and gp.duplicate_guard_enabled:
        still = []
        for it in kept:
            it["digest"] = _guard_content_digest(it["idx"], it["vals"])
            if it["digest"] in recent_digests:
                drops[it["oid"]] = "guard_replay_dup"
            else:
                still.append(it)
        kept = still
    if kept:
        dup_scales, groups = _guard_duplicate_scales([(it["idx"], it["vals"]) for it in kept], numel, gp)
        still = []
        for it, dup in zip(kept, dup_scales):
            if dup is None:
                drops[it["oid"]] = "guard_near_dup_cluster"
            else:
                it["dup"] = float(dup)
                still.append(it)
        dup_groups = [[kept[i]["oid"] for i in g if kept[i]["oid"] not in drops] for g in groups]
        kept = still
    dir_info: dict[str, Any] = {}
    if kept:
        mat = np.stack([_guard_sketch(it["idx"], it["vals"], numel, dim) for it in kept], axis=0)
        still = []
        for it, d_scale in zip(kept, _guard_direction_scales(mat, gp, dir_info)):
            if d_scale is None:
                drops[it["oid"]] = "guard_direction"
            else:
                it["dir"] = float(d_scale)
                still.append(it)
        kept = still
    return {"drops": drops, "kept": kept, "zero": zero, "shifted": shifted, "dup_groups": dup_groups,
            "all_norm_refused": all_norm_refused, "dir_info": dir_info}


def _guard_recompute_round(
    *,
    gp: IndependentGuardPolicy,
    policy: "IndependentPolicy",
    layout: SyntheticFragmentLayout,
    fragment_id: int,
    version: int,
    rows: Sequence[dict[str, Any]],
    baselines: dict[tuple[int, str], _GuardNormBaseline],
    accepted_index: Mapping[int, Mapping[int, set]],
    rejection_counts: Any,
    dup_history: dict[tuple[int, str], list[tuple[int, dict[bytes, int]]]],
    notes: dict[str, int],
    fail: Any,
    recorded_stats: Mapping[str, Any] | None = None,
    ramp_history: Mapping[int, Sequence[tuple]] | None = None,
    term: int | None = None,
    derived: Any = None,
) -> dict[str, Any]:
    """Recompute every decision of the sealed guards for one committed UPDATE round from the offers, and
    compare with what the home recorded. Nothing the record says about a guard decision is taken on trust
    except what is named below.

    `rows`: one per offer of the cohort the guards screened: every accepted contributor of the record and
    every contributor the record says a guard refused inside the merge. Each carries the offer as SENT
    (`packets`: class -> fresh, debt, g_norm, e_norm), its weight before the guards `w0`, `density`,
    `accepted` and, when refused, `rec_reason`; when accepted `rec_weight` and `rec_per_class`.

    The home closes a round in passes: an offer the guards refuse in one class while another class kept it
    is taken out and the round is closed again without it, at most twice. The passes are replayed here.

    Returns what the independent replay folds: `accepted` (rows, each with recomputed `cls_weight`,
    `cls_clip`, `lanes`, `weight`, `ev_weight`) and `extra_evidence` (weight, density of offers refused in
    the last pass, which the home still counted as cohort evidence).

    `rejection_counts`: the `GuardStandingLedger` of the record chain (a plain count per identity is taken
    as that many verified refusals). `ramp_history`: identity -> (fragment, version, recorded ramp position
    [, the home term of that record]) of every accepted row of an UPDATE record (an established identity:
    the sealed number of rounds; a record without pins, as every router round is: -1, a round that raised
    the home's count at a position nobody recorded). `term`: the home term of this record.

    `derived` (sealed `update_guards.recorded_ledger`): node id -> what the sealed ledger rule gives the
    identity in THIS round (`ramp_rounds`, `weight_scale`, `quarantined`, `action`), computed by the caller
    from the record chain (mesh/guards/recorded_ledger.py: the home's own rule over the records inside
    this record's frontier at this record's time). With it nothing of the home's state is taken from the
    record or bounded: who is refused as quarantined, every ramp position and every reputation factor
    must be exactly the derived one (`guard_unexpected_reject`, `guard_expected_reject`,
    `guard_ramp_position_not_derived`, `guard_reputation_factor_not_derived`); the factor acts once, in
    the merge, so a factor at arrival other than 1 is a divergence; the pins are required.

    With sealed `outer_arithmetic` every guarded round must carry the pins: a record without them is
    reported (`guard_pins_missing`) and then judged by the search described further down.

    A round whose record says its rows carry the home's pins (`<cls>.merge.guard.pins`) is judged FORWARD:
    each new identity's recorded ramp position must be one the record chain allows CAUSALLY: at least its
    earlier accepted rounds on this fragment; never below a position recorded for it in an earlier version
    of this fragment BY THE SAME HOME TERM (one home's count only grows; a home that took the fragment
    over rebuilt its count from the records it replayed and may hold fewer); and at most the number of
    distinct versions, not this fragment's own later ones, in which the chain shows it accepted AT A LOWER
    RECORDED POSITION or at a position nobody recorded (a position is the count of accepted rounds
    the home had committed, and each of those rounds was itself merged at a lower position: a position
    cannot be claimed from rounds that had not happened). Rounds of OTHER fragments cannot be placed
    before or after this one without the recorded guard ledger: there a position can still be claimed
    early from another fragment's rounds. The position, the reputation factor at the merge
    and at arrival are one value per offer: the classes of a row must agree. A
    recorded reputation factor is allowed only for an identity whose VERIFIED refusals reach the sealed number,
    a refused row marked as counted in the cohort must be one this checker's own passes leave in the
    closing fold, and the sealed rule run from those values must give the recorded weights and the recorded
    cohort evidence bit for bit. Nothing is searched. The list below describes what is taken from a record
    WITHOUT pins (a home built before they were recorded), where positions and factors are searched for.

    Taken from the record, because the state is not in the offers or the chain (counted in `notes`):
      * a refusal for reputation quarantine, for the grant store being unavailable or a citation too old, or
        by the reference machine: accepted as recorded; for quarantine only if the identity has at least
        the sealed number of earlier guard refusals somewhere in the record chain;
      * each identity's position on the new-identity ramp: the count of its earlier accepted rounds as the
        home held it. The chain bounds it (at least its earlier accepted rounds on this fragment, at most
        its accepted rounds on all fragments); inside the bounds the recorded weights decide;
      * which of several byte-identical offers the home received first, when no grant record orders them;
      * a reputation weight factor (throttle, probation) on an identity with enough earlier refusals;
      * the cohort size and weight behind `mass` in the classes that do not decode the rda lane
        (`recorded_stats`: `<cls>.merge.n_rda`, `<cls>.merge.sum_w_rda`). The home counts every offer of
        the cohort at the weight it was ADMITTED with: its weight before the guards times the reputation
        factor in force when it arrived, which may differ from the factor in force at the merge. The
        recorded pair is accepted only if some admissible assignment gives exactly it (each offer at
        factor 1, or for an identity with enough earlier refusals at a factor consistent with its merged
        weight; an offer refused for its sender's standing in or out), and is then what the fold uses.
        The digest alone cannot decide this: `mass` moves the momentum the fragment carries forward, and a
        wrong value often leaves the published bytes of that version unchanged.
    """
    def div(kind: str, row: Mapping[str, Any], expected: str, actual: str, detail: str = "") -> None:
        fail(OracleDivergence(
            kind=kind, fragment_id=fragment_id, version=version, expected=expected, actual=actual,
            offer_id=str(row["offer_id"]), node_id=int(row["node_id"]), detail=detail,
        ))

    classes = [c for c in sorted(layout.classes) if c in (_CLS_RDA, _CLS_AVG)]
    for cls_name in classes:
        if (fragment_id, cls_name) not in baselines:
            baselines[(fragment_id, cls_name)] = _GuardNormBaseline(gp, gp.norm_prior(cls_name))
    window = max(1, int(gp.duplicate_window_rounds))
    recent: dict[str, dict[bytes, int]] = {}
    for cls_name in classes:
        hist = dup_history.setdefault((fragment_id, cls_name), [])
        recent[cls_name] = {d: n for (r_id, dmap) in hist if version - window <= r_id < version for d, n in dmap.items()}

    ledger = (rejection_counts if isinstance(rejection_counts, GuardStandingLedger)
              else GuardStandingLedger.from_counts(gp, rejection_counts or {}))
    by_oid = {str(r["offer_id"]): r for r in rows}
    # one offer, one ramp position and one pair of reputation factors: its classes must agree
    for row in rows:
        if not row.get("accepted"):
            continue
        for pin_key, pin_default in (("guard_ramp_rounds", None), ("guard_rep_scale", 1.0), ("guard_intake_scale", 1.0)):
            seen_pin = {c_: (float(pc_[pin_key]) if pin_key in (pc_ or {}) else pin_default)
                        for c_, pc_ in (row.get("rec_per_class") or {}).items() if c_ in (_CLS_RDA, _CLS_AVG)}
            if len(set(seen_pin.values())) > 1:
                div("guard_pins_differ_between_classes", row, "one value for every class of the offer",
                    json.dumps({c_: seen_pin[c_] for c_ in sorted(seen_pin)}), pin_key)
    # a grant citation the data authority's records refuse is refused when the offer arrives: the offer
    # never joins the cohort (no pass sees it, it is no cohort evidence)
    at_intake = {str(r["offer_id"]): str(r["grant_refusal"]) for r in rows if r.get("grant_refusal") and r.get("grant_at_intake")}
    for row in rows:
        reason = str(row.get("rec_reason") or "")
        row["trusted_refusal"] = ""
        if derived is not None:
            # the recorded ledger: who is out is derived, not read from the record
            d_row = derived(int(row["node_id"]))
            if gp.reputation_enabled and d_row.quarantined:
                row["trusted_refusal"] = f"guard_quarantined_{d_row.action}"
                row["derived_refusal"] = True
                notes["quarantine_refusals_derived"] = notes.get("quarantine_refusals_derived", 0) + 1
            elif reason.startswith("guard_quarantined"):
                div("guard_unexpected_reject", row,
                    f"not quarantined: the recorded ledger gives this identity '{d_row.action}' in this round",
                    f"refused: {reason}", "the ledger is derived from the record chain")
            elif reason and reason.startswith(_GUARD_UNVERIFIABLE_PREFIXES):
                row["trusted_refusal"] = reason
                notes["refusals_taken_from_the_record:" + reason] = notes.get("refusals_taken_from_the_record:" + reason, 0) + 1
            for pc_d in (row.get("rec_per_class") or {}).values():
                if float((pc_d or {}).get("guard_intake_scale", 1.0)) != 1.0:
                    div("guard_reputation_factor_not_derived", row, "1.0 at arrival (the factor acts once, in the merge)",
                        f"{float(pc_d['guard_intake_scale'])!r} at arrival")
                    break
            continue
        if reason and reason.startswith(_GUARD_UNVERIFIABLE_PREFIXES):
            row["trusted_refusal"] = reason
            notes["refusals_taken_from_the_record:" + reason] = notes.get("refusals_taken_from_the_record:" + reason, 0) + 1
            if reason.startswith("guard_quarantined") and not ledger.can_quarantine(int(row["node_id"]), fragment_id, version):
                n_q, r_q = ledger.support(int(row["node_id"]), fragment_id, version)
                div("guard_unexpected_reject", row,
                    f"at least {max(2, gp.quarantine_after_rejections)} verified guard refusals of this identity in two rounds, "
                    "in records the chain does not place after this round",
                    f"{n_q} in {r_q} rounds", "refused as quarantined")

    # A refusal taken from the record (reputation quarantine and the like) is decided when the offer arrives
    # or, when the identity's standing changed after that, inside the merge: the record does not say which.
    # Arrived-and-refused never joins the cohort; refused inside the merge still counted as cohort evidence
    # of that pass. The passes below run without these offers; the caller tries the fold without and with
    # their evidence (`optional_evidence`).
    trusted = {str(r["offer_id"]): str(r["trusted_refusal"]) for r in rows if r.get("trusted_refusal")}
    live = [r for r in rows if str(r["offer_id"]) not in at_intake and str(r["offer_id"]) not in trusted]
    dropped: dict[str, set[str]] = {oid: {why} for oid, why in {**at_intake, **trusted}.items()}
    passes = 0
    last: dict[str, dict[str, Any]] = {}
    last_drops: set[str] = set()
    settled = True
    for attempt in range(3):
        passes += 1
        last = {c: _guard_screen_class(gp=gp, policy=policy, layout=layout, cls_name=c, rows=live,
                                       baseline=baselines[(fragment_id, c)], recent_digests=recent[c]) for c in classes}
        now: dict[str, set[str]] = {}
        for c in classes:
            for oid, why in last[c]["drops"].items():
                now.setdefault(oid, set()).add(why)
        for oid, whys in now.items():
            dropped.setdefault(oid, set()).update(whys)
        last_drops = set(now)
        kept_somewhere = {it["oid"] for c in classes for it in (last[c]["kept"] + last[c]["zero"])}
        dirty = any(oid in kept_somewhere for oid in now)
        if not dirty:
            break
        if attempt == 2:
            settled = False
            break
        live = [r for r in live if str(r["offer_id"]) not in dropped]
    notes["passes_over_guarded_rounds"] = notes.get("passes_over_guarded_rounds", 0) + passes
    if not settled:
        fail(OracleDivergence(
            kind="guard_round_not_settled", fragment_id=fragment_id, version=version,
            expected="a round the guards settle within three passes", actual="still refusing after the third",
        ))

    # Weights of the last pass: direction and duplicate multipliers, the ramp, the two share caps.
    out_rows: dict[str, dict[str, Any]] = {}
    for row in live:
        if str(row["offer_id"]) not in dropped:
            row["cls_weight"], row["cls_clip"], row["lanes"] = {}, {}, {}
            out_rows[str(row["offer_id"])] = row
    for cls_name in classes:
        res = last[cls_name]
        baseline = baselines[(fragment_id, cls_name)]
        class_numel = sum(ks.numel for ks in layout.keys_for_class(cls_name))
        survivors = [it for it in res["kept"] if it["oid"] not in dropped]
        for it in res["zero"]:
            if it["oid"] in out_rows:                      # an all-zero packet keeps its unguarded weight and lanes
                out_rows[it["oid"]]["cls_weight"][cls_name] = float(it["row"]["w0"])
                out_rows[it["oid"]]["lanes"][cls_name] = (it["g0"], it["e0"])
        weights: dict[str, float] = {}
        if survivors:
            # the home's order of operations: the duplicate multiplier, then the direction multiplier (only
            # when below 1), into one factor; the admitted weight times that factor; then the ramp
            def _mult(it_: Mapping[str, Any], dup_: float) -> float:
                m_ = 1.0 * float(dup_)
                if float(it_["dir"]) < 1.0 - 1e-9:
                    m_ *= float(it_["dir"])
                return m_

            base = {it["oid"]: float(it["row"]["w0"]) * _mult(it, it["dup"]) for it in survivors}
            recorded = {}
            for it in survivors:
                rec_pc = (it["row"].get("rec_per_class") or {}).get(cls_name) or {}
                if it["row"].get("accepted"):
                    recorded[it["oid"]] = float(rec_pc.get("guard_weight", it["row"]["rec_weight"]))
            bounds: dict[str, tuple[int, int]] = {}
            for it in survivors:
                mine = accepted_index.get(int(it["row"]["node_id"])) or {}
                lo = len({u for u in mine.get(fragment_id, ()) if u < version})
                hi = len({u for f, vs in mine.items() for u in vs if not (f == fragment_id and u >= version)})
                bounds[it["oid"]] = (lo, hi)
            counts = None
            why = "an offer the sealed guards keep has no recorded weight"
            pinned = (isinstance(recorded_stats, Mapping)
                      and float(recorded_stats.get(f"{cls_name}.merge.guard.pins", 0.0) or 0.0) == 1.0)
            if not pinned and (int(getattr(policy, "outer_arithmetic", 0) or 0) >= 1 or derived is not None):
                fail(OracleDivergence(
                    kind="guard_pins_missing", fragment_id=fragment_id, version=version,
                    expected=f"{cls_name}.merge.guard.pins = 1 (every guarded round of a run with sealed outer_arithmetic records what its weights read)",
                    actual="absent", detail=f"{cls_name}: judged by search instead; the search bounds are weaker than the recorded positions",
                ))
            if pinned and len(recorded) == len(survivors):
                # The home recorded what its weight rule read from its own state: each new identity's ramp
                # position (absent: established), the reputation factor at the merge and at arrival (absent:
                # 1). Each is checked against what the record chain allows, and the sealed rule run forward
                # from them must give the recorded weights bit for bit. Nothing is searched.
                r_max = int(gp.young_ramp_rounds)
                counts_p: dict[str, int] = {}
                rep_p: dict[str, float] = {}
                for it in survivors:
                    row_p = it["row"]
                    pc_p = (row_p.get("rec_per_class") or {}).get(cls_name) or {}
                    n_p = int(pc_p["guard_ramp_rounds"]) if "guard_ramp_rounds" in pc_p else r_max
                    lo_p, hi_p = bounds[it["oid"]]
                    if derived is not None:
                        d_p = derived(int(row_p["node_id"]))
                        t_p = float(pc_p.get("guard_rep_scale", 1.0))
                        if min(n_p, r_max) != int(d_p.ramp_rounds):
                            div("guard_ramp_position_not_derived", row_p,
                                f"{int(d_p.ramp_rounds)} (the distinct versions the record chain inside this record's frontier shows it accepted in)",
                                f"{n_p}", cls_name)
                        want_t = float(d_p.weight_scale) if gp.reputation_enabled else 1.0
                        if t_p != want_t:
                            div("guard_reputation_factor_not_derived", row_p,
                                f"{want_t!r} ('{d_p.action}' by the recorded ledger at this record's time)", f"{t_p!r} at the merge", cls_name)
                        counts_p[it["oid"]] = n_p
                        rep_p[it["oid"]] = t_p
                        row_p["intake_scale"] = float(pc_p.get("guard_intake_scale", 1.0))
                        notes["ramp_positions_derived"] = notes.get("ramp_positions_derived", 0) + 1
                        if t_p != 1.0:
                            notes["reputation_factors_derived"] = notes.get("reputation_factors_derived", 0) + 1
                        continue
                    if ramp_history is not None:
                        # causal: the distinct versions in which the chain shows the identity accepted at a
                        # LOWER recorded position (see the docstring); and never below an earlier version's
                        hist_p = ramp_history.get(int(row_p["node_id"])) or ()
                        n_eff = min(n_p, r_max)
                        hi_p = len({h_[1] for h_ in hist_p if h_[2] < n_eff and not (h_[0] == fragment_id and h_[1] >= version)})
                        prev_p = max([min(h_[2], r_max) for h_ in hist_p
                                      if h_[0] == fragment_id and h_[1] < version
                                      and (term is None or len(h_) < 4 or h_[3] is None or int(h_[3]) == int(term))] or [0])
                        lo_p = max(min(lo_p, r_max), prev_p)
                        if not (lo_p <= n_eff <= hi_p):
                            div("guard_ramp_position_not_allowed", row_p,
                                f"between {lo_p} (its earlier accepted rounds and positions on this fragment) and {hi_p} "
                                "(the distinct versions it was accepted in at a lower recorded position)", f"{n_p}", cls_name)
                    elif not (lo_p <= n_p <= hi_p or (n_p >= r_max and hi_p >= r_max)):
                        div("guard_ramp_position_not_allowed", row_p,
                            f"between {lo_p} and {hi_p} earlier accepted rounds (what the record chain shows)", f"{n_p}", cls_name)
                    counts_p[it["oid"]] = n_p
                    t_p = float(pc_p.get("guard_rep_scale", 1.0))
                    s_p = float(pc_p.get("guard_intake_scale", 1.0))
                    allowed_p = ledger.allowed_factors(int(row_p["node_id"]), fragment_id, version)
                    for what_p, f_p in (("at the merge", t_p), ("at arrival", s_p)):
                        if f_p not in allowed_p:
                            n_s, r_s = ledger.support(int(row_p["node_id"]), fragment_id, version)
                            div("guard_reputation_factor_not_allowed", row_p,
                                f"one of {list(allowed_p)}: this identity has {n_s} verified guard refusals in {r_s} rounds in records the chain "
                                f"does not place after this round (a half needs {max(2, gp.throttle_after_rejections)}, a quarter "
                                f"{max(2, gp.quarantine_after_rejections)} in two rounds)",
                                f"{f_p!r} {what_p}", cls_name)
                    rep_p[it["oid"]] = t_p
                    row_p["intake_scale"] = s_p
                    if t_p != 1.0 or s_p != 1.0:
                        notes["reputation_factors_taken_from_the_record"] = notes.get("reputation_factors_taken_from_the_record", 0) + 1
                    if lo_p != hi_p and lo_p < r_max:
                        notes["ramp_positions_bounded_not_pinned"] = notes.get("ramp_positions_bounded_not_pinned", 0) + 1
                notes["rounds_judged_from_recorded_ramp_positions"] = notes.get("rounds_judged_from_recorded_ramp_positions", 0) + 1
                firsts_choices: list[tuple[str, ...]] = [()]
                for g_oids in res["dup_groups"]:
                    live_g = [it_["oid"] for it_ in survivors if it_["oid"] in g_oids]
                    if len(live_g) > 1:
                        orders = {o: int(by_oid[o].get("grant_order", 0) or 0) for o in live_g}
                        if all(v_ > 0 for v_ in orders.values()) and len(set(orders.values())) == len(orders):
                            firsts_g = [min(live_g, key=lambda o: orders[o])]
                        else:
                            firsts_g = live_g
                            notes["byte_identical_groups_without_a_recorded_order"] = notes.get("byte_identical_groups_without_a_recorded_order", 0) + 1
                        firsts_choices = [c + (first,) for c in firsts_choices for first in firsts_g][:256]
                grouped_p = {o for g in res["dup_groups"] for o in g}
                for firsts in firsts_choices:
                    alt_p = {}
                    for it in survivors:
                        dup_v = float(it["dup"])
                        if it["oid"] in grouped_p and it["oid"] not in firsts:
                            dup_v = min(dup_v, _GUARD_DUP_COPY_SCALE)
                        m_p = 1.0 * rep_p[it["oid"]]
                        m_p *= dup_v
                        if float(it["dir"]) < 1.0 - 1e-9:
                            m_p *= float(it["dir"])
                        alt_p[it["oid"]] = (float(it["row"]["w0"]) * float(it["row"]["intake_scale"])) * m_p
                    got_p = _guard_weights_forward(alt_p, counts_p, gp)
                    if len(got_p) == len(recorded) and all(o in got_p and float(got_p[o]) == float(recorded[o]) for o in recorded):
                        counts, weights = counts_p, got_p
                        break
                if counts is None:
                    why = "the recorded ramp positions and reputation factors do not give the recorded weights under the sealed rule"
            elif len(recorded) == len(survivors):
                # byte-identical offers: every member but the first is scaled to 0.05; the first is the one
                # with the earliest completed grant when grant records order them, else the home's arrival
                # order, which is in no record: then each member is tried as the first
                choices: list[tuple[str, ...]] = [()]
                for g_oids in res["dup_groups"]:
                    live_g = [o for o in g_oids if o in base]
                    if len(live_g) > 1:
                        orders = {o: int(by_oid[o].get("grant_order", 0) or 0) for o in live_g}
                        if all(v > 0 for v in orders.values()) and len(set(orders.values())) == len(orders):
                            firsts = [min(live_g, key=lambda o: orders[o])]
                        else:
                            firsts = live_g
                            notes["byte_identical_groups_without_a_recorded_order"] = notes.get("byte_identical_groups_without_a_recorded_order", 0) + 1
                        choices = [c + (first,) for c in choices for first in firsts][:256]
                dup_of = {it["oid"]: float(it["dup"]) for it in survivors}
                it_of = {it["oid"]: it for it in survivors}
                grouped = {o for g in res["dup_groups"] for o in g}
                alts: list[dict[str, float]] = []
                for firsts in choices:
                    alt = dict(base)
                    for o in grouped:
                        if o in alt and o not in firsts:
                            alt[o] = float(it_of[o]["row"]["w0"]) * _mult(it_of[o], min(dup_of[o], _GUARD_DUP_COPY_SCALE))
                    alts.append(alt)
                # the count a home serving every fragment in step would hold: the identity's accepted version
                # numbers below this one (and, second, also this number on another fragment)
                direct: list[dict[str, int]] = []
                for same in (False, True):
                    cand_c = {}
                    for it in survivors:
                        mine = accepted_index.get(int(it["row"]["node_id"])) or {}
                        cand_c[it["oid"]] = len({u for f, vs in mine.items() for u in vs
                                                 if u < version or (same and u == version and f != fragment_id)})
                    direct.append(cand_c)

                def _fits(alt_w: Mapping[str, float], cand_c: Mapping[str, int]) -> bool:
                    got = _guard_weights_forward(alt_w, cand_c, gp)       # bit for bit, as the search below
                    return len(got) == len(recorded) and all(o in got and float(got[o]) == float(recorded[o]) for o in recorded)

                for alt in alts:
                    hit = next((c for c in direct if _fits(alt, c)), None)
                    if hit is not None:
                        counts, weights = dict(hit), _guard_weights_forward(alt, hit, gp)
                        break
                    counts, why = _guard_explain_weights(alt, recorded, bounds, gp)
                    if counts is not None:
                        weights = _guard_weights_forward(alt, counts, gp)
                        break
                if counts is None:
                    # a reputation factor on an identity with enough earlier refusals in the chain
                    all_suspects = [it["oid"] for it in survivors
                                    if ledger.can_throttle(int(it["row"]["node_id"]), fragment_id, version)]
                    suspects = all_suspects[:3]
                    trials: list[dict[str, float]] = [{}]
                    # first every such identity at one common factor (a whole cohort back from refusals),
                    # then each of up to three at its own
                    trials += [{o: f for o in all_suspects} for f in _GUARD_REPUTATION_FACTORS]
                    # each such identity at the factor its own recorded weight shows (no cap binding)
                    shown = {}
                    for o in all_suspects:
                        ratio = recorded[o] / max(alts[0][o], 1e-300)
                        f_near = min(_GUARD_REPUTATION_FACTORS, key=lambda f: abs(ratio / f - 1.0))
                        if abs(ratio / f_near - 1.0) < 1e-6:
                            shown[o] = f_near
                    if shown:
                        trials.append(shown)
                    # each such identity at every factor that leaves a ramp value (or 1) as its ratio: several
                    # identities at different factors, new ones among them, when no cap binds
                    ramp_vals = [gp.ramp_scale(n_r) for n_r in range(max(0, gp.young_ramp_rounds) + 1)]
                    per_suspect: list[list[tuple[str, float]]] = []
                    for o in all_suspects:
                        ratio = recorded[o] / max(alts[0][o], 1e-300)
                        fits_f = [f for f in (1.0,) + _GUARD_REPUTATION_FACTORS
                                  if any(abs(ratio / f - rv) <= 1e-9 * max(1.0, rv) for rv in ramp_vals)]
                        if fits_f and fits_f != [1.0]:
                            per_suspect.append([(o, f) for f in fits_f])
                    n_combos = 1
                    for opts in per_suspect:
                        n_combos *= len(opts)
                    if per_suspect and n_combos <= 256:
                        trials += [{o: f for o, f in combo if f != 1.0} for combo in itertools.product(*per_suspect)]
                    own: list[dict[str, float]] = [{}]
                    for o in suspects:
                        own = [dict(t, **{o: f}) for t in own for f in (1.0,) + _GUARD_REPUTATION_FACTORS]
                    trials += own[1:]
                    for alt in alts:
                        for t in trials[1:]:
                            alt2 = {o: w * t.get(o, 1.0) for o, w in alt.items()}
                            hit = next((c for c in direct if _fits(alt2, c)), None)
                            counts = dict(hit) if hit is not None else _guard_explain_weights(alt2, recorded, bounds, gp)[0]
                            if counts is not None:
                                weights = _guard_weights_forward(alt2, counts, gp)
                                # the ledger's factor acts when the offer arrives and again in the merge; how
                                # the product splits is in no record (see the cohort evidence below)
                                for o, f in t.items():
                                    by_oid[o]["rep_factor"] = float(f)
                                notes["weights_explained_with_a_reputation_factor"] = notes.get("weights_explained_with_a_reputation_factor", 0) + 1
                                break
                        if counts is not None:
                            break
                if counts is not None and gp.young_ramp_rounds > 0:
                    free = sum(1 for o in counts if bounds[o][0] < gp.young_ramp_rounds and bounds[o][0] != bounds[o][1])
                    notes["ramp_positions_bounded_not_pinned"] = notes.get("ramp_positions_bounded_not_pinned", 0) + free
            if counts is None and len(recorded) != len(survivors):
                # the record refuses an offer the sealed guards keep (reported below as such): the weights
                # of a cohort the guards never formed cannot be judged; the replay folds the kept offers
                weights = {it["oid"]: recorded.get(it["oid"], base[it["oid"]]) for it in survivors}
            elif counts is None:
                worst = max(survivors, key=lambda it: abs(recorded.get(it["oid"], 0.0) / max(float(it["row"]["w0"]), 1e-300) - 1.0))
                seen = {"class": cls_name, "why": why, "cohort": len(survivors), "direction": res["dir_info"],
                        "byte_identical_groups": [len(g) for g in res["dup_groups"]],
                        "node: recorded/unguarded, direction x duplicate multiplier here": {
                            str(int(it["row"]["node_id"])): [round(recorded.get(it["oid"], 0.0) / max(float(it["row"]["w0"]), 1e-300), 9),
                                                              round(it["dir"] * it["dup"], 9)] for it in survivors[:24]}}
                div("guard_weight_unexplained", worst["row"],
                    "weights the sealed ramp, direction scale, duplicate screen and share caps can give",
                    json.dumps({str(int(it["row"]["node_id"])): round(recorded.get(it["oid"], 0.0), 6) for it in survivors[:8]}),
                    f"{cls_name}: {why} | " + json.dumps(seen))
                weights = dict(recorded)                    # the replay then shows what the bytes say
        accepted_norms: list[float] = []
        digests: dict[bytes, int] = {}
        radial_raw = policy.effective_radial_target() == "raw"
        if not survivors:
            pinned = False
        for it in survivors:
            row = it["row"]
            w = float(weights.get(it["oid"], 0.0))
            if w <= 0.0:
                dropped.setdefault(it["oid"], set()).add("guard_zero_weight")
                last_drops.add(it["oid"])
                continue
            unit = cls_name == _CLS_RDA
            exp_g = it["g0"] * it["clip"] if unit else it["g0"]
            exp_e = min(it["e0"], exp_g * gp.max_e_norm_ratio) if exp_g > 0.0 else it["e0"]
            exp_clip = 1.0 if (unit or it["clip"] >= 1.0 - 1e-9) else it["clip"]
            if row.get("accepted"):
                rec_pc = (row.get("rec_per_class") or {}).get(cls_name) or {}
                rec_g = float(rec_pc.get("g_norm", it["g0"]))
                rec_e = float(rec_pc.get("e_norm", it["e0"]))
                rec_clip = float(rec_pc.get("guard_clip_scale", 1.0))
                if rec_g != exp_g or rec_clip != exp_clip:          # bit for bit: these numbers are folded
                    div("guard_clip_mismatch", row,
                        f"g_norm {exp_g!r} clip {exp_clip!r}", f"g_norm {rec_g!r} clip {rec_clip!r}",
                        f"{cls_name}: sent g_norm {it['g0']!r}, norm {it['norm']!r}")
                if rec_e != exp_e:
                    div("guard_lane_mismatch", row, f"e_norm {exp_e!r}", f"e_norm {rec_e!r}", cls_name)
            if it["oid"] in out_rows:
                out_rows[it["oid"]]["cls_weight"][cls_name] = w
                out_rows[it["oid"]]["cls_clip"][cls_name] = exp_clip
                out_rows[it["oid"]]["lanes"][cls_name] = (exp_g, exp_e)
            if pinned:
                # a home that records its pins enters the norm the merge USED (the record's `n_used`: for a
                # clipped offer the norm of the scaled values), as a successor replaying the record does
                if it["clip"] >= 1.0 - 1e-9 and not (unit and it["clip"] != 1.0):
                    eff = it["norm"]
                elif unit:
                    eff = exp_g if radial_raw else _f64_norm(np.asarray(it["raw"], dtype=np.float32) * np.float32(exp_g))
                else:
                    eff = _f64_norm(np.asarray(it["raw"], dtype=np.float32) * np.float32(it["clip"]))
                if math.isfinite(policy.rms_clip):
                    eff = min(eff, float(policy.rms_clip) * math.sqrt(float(class_numel)))
                if row.get("accepted"):
                    rec_n = float(((row.get("rec_per_class") or {}).get(cls_name) or {}).get("n_used", eff))
                    if rec_n != eff:
                        div("guard_lane_mismatch", row, f"n_used {eff!r}", f"n_used {rec_n!r}", cls_name)
            else:
                eff = it["norm"] * it["clip"]
                if math.isfinite(policy.rms_clip):
                    eff = min(eff, float(policy.rms_clip) * math.sqrt(max(1, class_numel)))
            accepted_norms.append(eff)
            if "digest" in it:
                digests[it["digest"]] = int(row["node_id"])
        baseline.commit(accepted_norms, res["shifted"])
        hist = dup_history[(fragment_id, cls_name)]
        hist.append((int(version), digests))
        del hist[: max(0, len(hist) - (window + 1))]

    # The record against the recomputed decisions: who is refused, and why.
    for oid in [o for o in out_rows if o in dropped]:
        out_rows.pop(oid)
    for row in rows:
        oid = str(row["offer_id"])
        whys = dropped.get(oid)
        if row.get("accepted") and whys:
            div("guard_expected_reject", row, "refused: " + ", ".join(sorted(whys)), "accepted")
        elif not row.get("accepted"):
            reason = str(row.get("rec_reason") or "")
            if not whys:
                div("guard_unexpected_reject", row, "kept by every sealed guard", f"refused: {reason}")
            elif reason not in whys and (not row.get("trusted_refusal") or row.get("derived_refusal")):
                div("guard_reject_reason_mismatch", row, ", ".join(sorted(whys)), reason)

    sent_rda_g = {str(r["offer_id"]): (float(r["packets"][_CLS_RDA][2]) if r["packets"].get(_CLS_RDA) is not None else 0.0) for r in rows}
    accepted_rows = []
    for oid, row in out_rows.items():
        rda_w = row["cls_weight"].get(_CLS_RDA)
        row["ev_weight"] = float(row["w0"])
        row["weight"] = float(rda_w if rda_w is not None else next(iter(row["cls_weight"].values()), row["w0"]))
        row["packets"] = {c: (p[0], p[1], *row["lanes"].get(c, (p[2], p[3]))) for c, p in row["packets"].items()}
        if row.get("accepted") and float(row["rec_weight"]) != row["weight"]:
            div("guard_weight_unexplained", row, f"{row['weight']!r}", f"{float(row['rec_weight'])!r}", "the row's weight")
        accepted_rows.append(row)

    # Cohort evidence: every offer of the last pass's cohort whose rda lane is not zero, at the weight it
    # was admitted with, added in node order (the order the home adds them in).
    suspect = lambda nid: derived is None and ledger.can_throttle(int(nid), fragment_id, version)  # noqa: E731
    members: list[tuple[int, str, float, tuple[float, ...], bool]] = []   # node, offer, weight, factors, optional
    for oid, row in out_rows.items():
        if sent_rda_g.get(oid, 0.0) > 0.0 and float(row["w0"]) > 0.0:
            members.append((int(row["node_id"]), oid, float(row["w0"]),
                            _GUARD_INTAKE_FACTORS_FOR.get(float(row.get("rep_factor", 1.0)), (1.0,)), False))
    for oid in sorted(last_drops):
        row = by_oid[oid]
        if sent_rda_g.get(oid, 0.0) > 0.0 and float(row["w0"]) > 0.0:
            members.append((int(row["node_id"]), oid, float(row["w0"]),
                            ((1.0, 0.5, 0.25) if suspect(row["node_id"]) else (1.0,)), False))
    for oid in sorted(trusted):
        row = by_oid[oid]
        if passes == 1 and sent_rda_g.get(oid, 0.0) > 0.0 and float(row["w0"]) > 0.0:
            # refused for its sender's standing: on arrival (never in the cohort) or inside the merge (counted)
            members.append((int(row["node_id"]), oid, float(row["w0"]), (1.0, 0.5, 0.25), True))
    pins_round = isinstance(recorded_stats, Mapping) and any(
        k.endswith(".merge.guard.pins") and float(v or 0.0) == 1.0 for k, v in recorded_stats.items())
    if pins_round:
        # The record says which refused offers were in the cohort of the fold the round closed with, and at
        # which factor every offer was admitted: one admission, no alternatives.
        def _pin(row_: Mapping[str, Any], key_: str, default_: float) -> float:
            for pc_ in (row_.get("rec_per_class") or {}).values():
                if key_ in (pc_ or {}):
                    return float(pc_[key_])
            return default_

        marked = {str(r["offer_id"]) for r in rows if not r.get("accepted") and _pin(r, "guard_cohort", 0.0) == 1.0}
        must = {oid for oid in last_drops if oid not in trusted}
        may = must | ({oid for oid in trusted} if passes == 1 else set())
        for oid in sorted((must - marked) | (marked - may)):
            div("guard_evidence_unexplained", by_oid[oid],
                "in the cohort of the closing fold" if oid in must else "not in the cohort of the closing fold",
                "marked as in it" if oid in marked else "not marked",
                "which refused offers the record counts as cohort evidence")
        members = []
        for oid, row in out_rows.items():
            if sent_rda_g.get(oid, 0.0) > 0.0 and float(row["w0"]) > 0.0:
                members.append((int(row["node_id"]), oid, float(row["w0"]), (float(row.get("intake_scale", _pin(row, "guard_intake_scale", 1.0))),), False))
        for oid in sorted(marked):
            row = by_oid[oid]
            s_r = _pin(row, "guard_intake_scale", 1.0)
            if s_r not in ledger.allowed_factors(int(row["node_id"]), fragment_id, version):
                div("guard_reputation_factor_not_allowed", row, "factor 1, or 0.5 or 0.25 for an identity with enough earlier refusals",
                    f"{s_r!r} at arrival", "a refused offer counted as cohort evidence")
            if sent_rda_g.get(oid, 0.0) > 0.0 and float(row["w0"]) > 0.0:
                members.append((int(row["node_id"]), oid, float(row["w0"]), (s_r,), False))
    members.sort(key=lambda m: (m[0], m[1]))
    plain = (0, 0.0)
    states: set[tuple[int, float]] = {(0, 0.0)}
    for _nid, _oid, w_m, factors, optional in members:
        if not optional:
            plain = (plain[0] + 1, plain[1] + w_m * factors[0])
        nxt: set[tuple[int, float]] = set(states) if optional else set()
        for n_s, sum_s in states:
            for f_m in factors:
                nxt.add((n_s + 1, sum_s + w_m * f_m))
        states = nxt
        if len(states) > 200_000:
            states = {plain}
            notes["cohort_evidence_search_cut_short"] = notes.get("cohort_evidence_search_cut_short", 0) + 1
            break
    evidence: dict[str, tuple[int, float]] = {}
    for cls_name in classes:
        if cls_name == _CLS_RDA:
            continue
        n_key, w_key = f"{cls_name}.merge.n_rda", f"{cls_name}.merge.sum_w_rda"
        if isinstance(recorded_stats, Mapping) and n_key in recorded_stats and w_key in recorded_stats:
            rec_pair = (int(recorded_stats[n_key]), float(recorded_stats[w_key]))
            if rec_pair not in states:
                fail(OracleDivergence(
                    kind="guard_evidence_unexplained", fragment_id=fragment_id, version=version,
                    expected=f"{plain[0]} offers of weight {plain[1]!r} (or another admissible count of the cohort)",
                    actual=f"{rec_pair[0]} offers of weight {rec_pair[1]!r}",
                    detail=f"{cls_name}: the recorded cohort size and weight behind mass are not what any admissible "
                           f"admission of this cohort gives ({len(members)} offers, {len(states)} admissible pairs)",
                ))
            elif rec_pair != plain:
                notes["rounds_folded_with_cohort_evidence_only_the_home_s_standing_explains"] = notes.get(
                    "rounds_folded_with_cohort_evidence_only_the_home_s_standing_explains", 0) + 1
            # without recorded pins: what the bytes say, judged admissible or reported above; with them this
            # checker's own sum (the one admission the record describes), which must be the recorded pair
            evidence[cls_name] = plain if pins_round else rec_pair
        else:
            evidence[cls_name] = plain
    return {"accepted": accepted_rows, "evidence": evidence, "passes": passes,
            "extra_evidence": [], "optional_evidence": []}


def _guard_noop_round(
    *, gp: IndependentGuardPolicy, policy: "IndependentPolicy", layout: SyntheticFragmentLayout, fragment_id: int,
    rows: Sequence[dict[str, Any]], baselines: dict[tuple[int, str], _GuardNormBaseline],
) -> None:
    """A committed NOOP of a guarded fragment: when the guards refused every offer of a class for its norm,
    the running bound counts the round towards its recovery (a fleet whose norms all moved is let back in
    after the sealed number of such rounds)."""
    for cls_name in [c for c in sorted(layout.classes) if c in (_CLS_RDA, _CLS_AVG)]:
        baseline = baselines.get((fragment_id, cls_name))
        if baseline is None:
            baseline = baselines[(fragment_id, cls_name)] = _GuardNormBaseline(gp, gp.norm_prior(cls_name))
        res = _guard_screen_class(gp=gp, policy=policy, layout=layout, cls_name=cls_name, rows=rows,
                                  baseline=baseline, recent_digests={})
        if res["all_norm_refused"]:
            baseline.all_refused(res["all_norm_refused"])


def verify_fleet_independent(
    *,
    genesis_dir: str | Path,
    sealed_policy: Mapping[str, Any] | None,
    records_by_fragment: Mapping[int, Sequence[Any]],
    record_proofs: Mapping[str, Mapping[str, Any]] | None = None,
    submissions: Sequence[Mapping[str, Any]] = (),
    learner_receipts: Sequence[Mapping[str, Any]] = (),
    install_journals: Sequence[Mapping[str, Any]] = (),
    expert_payloads: Sequence[bytes] = (),
    owner_node_ids: Sequence[int] = (),
    replay_fragments: Sequence[int] | None = None,
    require_home_proofs: bool = False,
    require_all_fragments_advancing: bool = False,
    seed: int = 1337,
    update_guards: Mapping[str, Any] | None = None,
    retained_offers: Mapping[str, Mapping[str, Any]] | None = None,
    acknowledged_offers: Sequence[Mapping[str, Any]] = (),
    grant_records: Mapping[str, Mapping[str, Any]] | None = None,
    grant_identities: Mapping[int, str] | None = None,
    state_out: dict | None = None,
    require_whole_record_signatures: bool = False,
    served_record_fields: Mapping[str, Any] | None = None,
    require_learner_signatures: bool = False,
    max_unverified_counted_refusals: int | None = None,
    max_unverified_refusal_rate: float | None = None,
    max_unverified_uncounted_refusals: int | None = None,
) -> IndependentOracleReport:
    """Run the fully independent pure-NumPy oracle over a completed simulation run.

    `max_unverified_uncounted_refusals`: the most recorded refusals of ONE identity that the home's rule
    does not count and this checker cannot verify (retry refusals: the grant store unavailable, a citation
    too old). Default: 8 or a quarter of the identity's rows, whichever is more; a negative number: no limit.

    `max_unverified_counted_refusals`: the most recorded refusals of ONE identity that the home's
    reputation rule counts and this checker cannot verify from the offers and the chain (a refusal decided
    when the offer arrived for a reason not recomputed here, a refusal by the reference machine). More is a
    divergence (`guard_unverified_refusals_over_the_limit`). Default: one fewer than the sealed number of
    refusals that reduces a weight, so that the refusals nobody can check could never, even in the home's
    own ledger, unlock a consequence. `max_unverified_refusal_rate`: when given, also the highest share of
    one identity's rows (8 rows or more) that may be refusals this checker cannot verify, counted or not.
    Both are reported per identity in the report's `unverified_refusals` whatever the limits.

    `require_whole_record_signatures`: every record must come with the home's second signature (the term and
    the whole record by hash). A record whose proof carries one is always checked against it; a failure is a
    divergence when the signature is required or the collector gave the served fields, and is otherwise only
    counted (`home_record_signatures_not_verified`), because this checker may not hold the served form.
    `require_learner_signatures`: every ACCEPTED offer must be a retained offer that carries its learner's
    node-auth header and envelope (`auth`, `envelope`), and the signature must verify; a retained offer that
    carries them is always checked. A signature that binds the scalars covers exactly the norms, counts and
    grant ids this checker folds.
    `served_record_fields`: top-level fields a record carries as a relay serves it that the record objects
    given here do not (the binding to the sealed home map); without it that binding is formed from the
    sealed policy when the policy seals the map as fragment=home pairs.
    `state_out`: when a dict is given it receives, per replayed fragment, the state this checker carries
    after the last version it folded (`version`, `u`: class -> momentum, `residual`, `pub`): what a
    home's own state must equal bit for bit. The digest of a version covers the published values only.

    `update_guards` is the run object's sealed block of that name (None or disabled: the guards
    are not in the run and nothing below that concerns them is consulted).

    `retained_offers`: offer id -> the offer as the relays hold it (`node_id`, `c_tokens`, `c_steps`,
    `density`, `grant_ids`, `lanes`: class -> `fresh`, `debt` bytes, `g_norm`, `e_norm` and optionally
    `fresh_cid`, `debt_cid`). An offer given here is judged from these bytes; any other is rebuilt from
    its entry in `submissions` (possible only for the simulator's honest learners).
    `acknowledged_offers`: offers a relay acknowledged (`offer_id`, `fragment_id`, `version`, `node_id`):
    each must be in the record of the version it was sent for, so a home cannot leave one out unseen.
    `grant_records` (range id -> `participant_id`, `completed`, `completed_tokens`, `completion_order`) and
    `grant_identities` (node id -> participant id): the data authority's completed-grant records, needed
    to judge a run with `enforce_grant_scope` sealed."""
    layouts, genesis_digests, man = load_layouts_from_genesis(genesis_dir)
    policy = IndependentPolicy.from_sealed_policy(sealed_policy)
    guard_policy = IndependentGuardPolicy.from_sealed(update_guards)
    guard_accepted: dict[int, dict[int, set[int]]] = {}  # node -> fragment -> versions it was accepted in
    guard_baselines: dict[tuple[int, str], _GuardNormBaseline] = {}
    guard_ramp_hist: dict[int, list[tuple]] = {}   # node -> (fragment, version, recorded ramp position or -1, home term)
    ack_version = {str(a_["offer_id"]): int(a_["version"]) for a_ in acknowledged_offers if "version" in a_}
    guard_dup_history: dict[tuple[int, str], list[tuple[int, dict[bytes, int]]]] = {}
    guard_notes: dict[str, int] = {}
    retained = {str(k): v for k, v in (retained_offers or {}).items()}
    grant_book = None
    if guard_policy is not None and guard_policy.enforce_grant_scope:
        if grant_records is None:
            guard_policy = dc_replace(guard_policy, not_modelled=guard_policy.not_modelled + (
                "enforce_grant_scope is sealed and no grant records were given to the checker",))
        else:
            grant_book = IndependentGrantBook(grant_records, grant_identities or {}, guard_policy.tokens_per_step)
    guard_ledger = None
    if guard_policy is not None:
        guard_ledger = GuardStandingLedger(
            guard_policy, verified_grant_reasons=grant_book is not None, replayed_fragments=replay_fragments,
            router_fragments=[f for f, l_ in layouts.items() if l_.is_router_fragment])
    owner_set = {int(n) for n in owner_node_ids}

    run_id = str((sealed_policy or {}).get("run_id") or man.get("run_id") or "")
    home_pubkeys: dict[str, bytes] = {}
    for relay_b, hv in ((sealed_policy or {}).get("home_pubkeys") or {}).items():
        home_pubkeys[str(relay_b)] = bytes.fromhex(hv) if isinstance(hv, str) else bytes(hv)

    sub_by_offer: dict[str, Mapping[str, Any]] = {}
    fault_offers: set[str] = set()
    for s in submissions:
        oid = str(s["offer_id"])
        sub_by_offer[oid] = s
        if str(s.get("fault_mode", "none")) != "none":
            fault_offers.add(oid)

    divergences: list[OracleDivergence] = []
    learner_sig_seen: set[str] = set()
    learner_sig_counts: dict[str, int] = {}

    def _fail(div: OracleDivergence) -> None:
        divergences.append(div)

    if guard_policy is not None:
        for what in guard_policy.not_modelled:
            _fail(OracleDivergence(
                kind="guard_not_modelled", fragment_id=-1, version=0,
                expected="a sealed guard setting this oracle models", actual=what,
                detail="the run cannot be judged exactly with this setting sealed",
            ))
    ledger_index = build_recorded_ledger_index(
        guard_policy, update_guards, records_by_fragment, sorted(layouts), record_proofs, _fail)

    authoritative_digests: dict[tuple[int, int], str] = {
        (int(fid), 0): str(dig) for fid, dig in genesis_digests.items()
    }
    authoritative_records: dict[tuple[int, int], Any] = {}

    versions_checked = 0
    updates_checked = 0
    noops_checked = 0
    accepted_offers_checked = 0
    fault_offers_accepted = 0
    home_proofs_verified = 0
    home_record_signatures_verified = 0
    home_record_signatures_not_verified = 0
    per_fragment: dict[int, dict[str, Any]] = {}
    # the sealed operator key that alone resumes a halted fragment (None: the run seals none)
    halt_stops_checked = 0
    halt_resumes_verified = 0
    operator_pubkey: bytes | None = None
    _op_raw = (sealed_policy or {}).get("halt_resume_pubkey")
    if _op_raw is not None:
        try:
            operator_pubkey = bytes.fromhex(_op_raw) if isinstance(_op_raw, str) else bytes(_op_raw)
            if len(operator_pubkey) != 32:
                raise ValueError("not 32 bytes")
        except (ValueError, TypeError) as _exc:
            operator_pubkey = None
            _fail(OracleDivergence(
                kind="halt_resume_pubkey_unreadable", fragment_id=-1, version=0,
                expected="legacy_trunk_home.halt_resume_pubkey: 32 bytes as hex", actual=str(_exc)))

    # 1. Chain integrity, home signatures, contributor cross-check against learner submissions
    for fid in sorted(layouts):
        lay = layouts[fid]
        recs = sorted(records_by_fragment.get(fid, ()), key=lambda r: int(r.version))
        expected_prev = genesis_digests[fid]
        expected_v = 1
        frag_updates = 0
        frag_noops = 0
        frag_admitted = 0
        halted_at: int | None = None        # the version of the halt record that stopped this fragment, until resumed
        halts_in_a_row = 0

        for rec in recs:
            v = int(rec.version)
            versions_checked += 1
            authoritative_records[(fid, v)] = rec
            if v != expected_v:
                _fail(OracleDivergence(
                    kind="version_gap_or_misorder",
                    fragment_id=fid, version=v,
                    expected=f"v={expected_v}", actual=f"v={v}",
                ))
            if str(rec.prev_digest) != expected_prev:
                _fail(OracleDivergence(
                    kind="prev_digest_chain_break",
                    fragment_id=fid, version=v,
                    expected=expected_prev, actual=str(rec.prev_digest),
                ))

            # Home Ed25519 signature check
            pkey = f"{fid}:{v}"
            proof = (record_proofs or {}).get(pkey)
            if proof is not None and home_pubkeys:
                ok_sig, why_sig = _verify_home_record_proof(
                    run_id=run_id,
                    run_epoch=int(rec.run_epoch),
                    fragment_id=fid,
                    version=v,
                    prev_digest=str(rec.prev_digest),
                    digest=str(rec.digest),
                    blob_cid=str(rec.blob_cid),
                    kind=str(rec.kind),
                    proof=proof,
                    home_pubkeys=home_pubkeys,
                )
                if ok_sig:
                    home_proofs_verified += 1
                else:
                    _fail(OracleDivergence(
                        kind="invalid_home_signature",
                        fragment_id=fid, version=v,
                        expected="valid Ed25519 home signature", actual=why_sig,
                    ))
            elif require_home_proofs and home_pubkeys:
                _fail(OracleDivergence(
                    kind="missing_home_signature",
                    fragment_id=fid, version=v,
                    expected=f"home signature for {pkey}", actual="absent",
                ))

            # the home's second signature: the term and the whole record (every field a relay could alter)
            if proof is not None and home_pubkeys and proof.get("term_sig_hex") not in (None, ""):
                rec_served = dict(rec.to_dict() if hasattr(rec, "to_dict") else rec)
                rec_served.update(served_record_fields or {})
                ok_whole, why_whole = _verify_home_whole_record_proof(
                    run_id=run_id, record=rec_served, proof=proof, home_pubkeys=home_pubkeys)
                if not ok_whole and "home_map_digest" not in rec_served:
                    # the record object does not carry the served record's binding to the sealed home map
                    map_digest = _sealed_home_map_digest(sealed_policy, int(rec.run_epoch))
                    if map_digest is not None:
                        ok_whole, why_whole = _verify_home_whole_record_proof(
                            run_id=run_id, record={**rec_served, "home_map_digest": map_digest},
                            proof=proof, home_pubkeys=home_pubkeys)
                if ok_whole:
                    home_record_signatures_verified += 1
                elif require_whole_record_signatures or served_record_fields is not None:
                    _fail(OracleDivergence(
                        kind="invalid_home_record_signature", fragment_id=fid, version=v,
                        expected="the home's signature over the term and the whole record as given to this checker",
                        actual=why_whole,
                    ))
                else:
                    # Not required, and the collector did not say what a served record carries beside the
                    # record object: this checker may simply not hold the form the home signed (a run with
                    # dynamic homes binds its records to a home map no sealed key spells out). Counted, not
                    # judged; a caller that needs the answer requires the signature.
                    home_record_signatures_not_verified += 1
            elif require_whole_record_signatures and home_pubkeys:
                _fail(OracleDivergence(
                    kind="missing_home_record_signature", fragment_id=fid, version=v,
                    expected=f"a proof for {pkey} that covers the term and the whole record", actual="absent",
                ))

            # Sealed halt_resume_pubkey: a fragment its home's circuit breaker stopped (the halt record says
            # so) continues only with a NOOP "resume" that carries the sealed operator key's signature for
            # exactly that halt. A FINAL record may seal a stopped fragment.
            _hr_stats = rec.stats if isinstance(rec.stats, Mapping) else {}
            _hr_stop = str(rec.reason) == "halt" and float(_hr_stats.get("halt.stop", 0.0) or 0.0) == 1.0
            if rec.kind != _KIND_UPDATE and str(rec.reason) == "resume":
                if halted_at is None:
                    _fail(OracleDivergence(
                        kind="halt_resume_without_halt", fragment_id=fid, version=v,
                        expected="a resume record directly after the halt record that stopped the fragment",
                        actual="the record before it did not stop the fragment"))
                elif operator_pubkey is None:
                    _fail(OracleDivergence(
                        kind="halt_resume_without_sealed_operator_key", fragment_id=fid, version=v,
                        expected="legacy_trunk_home.halt_resume_pubkey sealed by the run", actual="the run seals no operator key",
                        detail="nobody this run names could have resumed the fragment"))
                else:
                    _why = _halt_resume_signature_refusal(
                        operator_pubkey, _hr_stats, run_id=run_id, run_epoch=int(rec.run_epoch), fragment_id=fid,
                        halt_version=v - 1, halt_digest=str(rec.prev_digest))
                    if _why:
                        _fail(OracleDivergence(
                            kind="halt_resume_not_signed_by_operator", fragment_id=fid, version=v,
                            expected=f"the sealed operator key's signature for the halt of fragment {fid} at version {v - 1}",
                            actual=_why))
                    else:
                        halt_resumes_verified += 1
                halted_at = None
            elif halted_at is not None and not bool(getattr(rec, "final", False)):
                _fail(OracleDivergence(
                    kind="publication_after_halt_without_resume", fragment_id=fid, version=v,
                    expected=f"a resume record signed by the operator after the halt at version {halted_at}",
                    actual=f"{rec.kind} {rec.reason!s}".strip(),
                    detail="the home's circuit breaker stopped this fragment and a round was opened without the operator"))
                halted_at = None
            # With the key sealed the breaker's limit is fixed at three consecutive halts (an UPDATE or a
            # resume ends a run of halts; other NOOPs do not): the third must carry the stop mark, and the
            # fragment is halted from there whether the home wrote the mark or not.
            if rec.kind == _KIND_UPDATE or (rec.kind != _KIND_UPDATE and str(rec.reason) == "resume"):
                halts_in_a_row = 0
            elif str(rec.reason) == "halt":
                halts_in_a_row += 1
                if _op_raw is not None and halts_in_a_row >= 3 and not _hr_stop:
                    _fail(OracleDivergence(
                        kind="halt_limit_reached_without_stop_mark", fragment_id=fid, version=v,
                        expected="halt.stop = 1 on the third consecutive halt (the run seals the operator key)",
                        actual=f"consecutive halt {halts_in_a_row} without the mark"))
                    halted_at = v
            if _hr_stop:
                halted_at = v
                halt_stops_checked += 1

            if rec.kind == _KIND_UPDATE:
                updates_checked += 1
                frag_updates += 1
            else:
                noops_checked += 1
                frag_noops += 1

            seen_nodes: set[int] = set()
            rec_pins = {k.split(".merge.guard.pins")[0] for k, v_ in (rec.stats.items() if isinstance(rec.stats, Mapping) else ())
                        if k.endswith(".merge.guard.pins") and float(v_ or 0.0) == 1.0}
            for c in rec.contributors:
                if guard_ledger is not None:
                    kind_c = guard_reason_kind(c.disposition) if c.disposition != _ACCEPTED else ""
                    guard_ledger.note_row(
                        fid, v, int(c.node_id), c.disposition, offer_version=ack_version.get(str(c.offer_id)),
                        reproduced=(kind_c in _GUARD_INTAKE_REPRODUCIBLE and str(c.offer_id) in retained
                                    and guard_intake_refusal_reproduced(update_guards, kind_c, dict(retained[str(c.offer_id)], c_tokens=int(c.c_tokens)))))
                if c.disposition != _ACCEPTED:
                    continue
                nid = int(c.node_id)
                if guard_policy is not None and rec.kind == _KIND_UPDATE:
                    # every accepted round raises the home's count for the identity, a router round too
                    # (it records no position: -1, lower than any)
                    pos_h = -1
                    for cls_p in sorted(rec_pins):
                        pc_h = (c.per_class or {}).get(cls_p)
                        if pc_h is not None:
                            pos_h = int(pc_h["guard_ramp_rounds"]) if "guard_ramp_rounds" in pc_h else int(guard_policy.young_ramp_rounds)
                            break
                    guard_ramp_hist.setdefault(nid, []).append((fid, v, pos_h, int(getattr(rec, "term", 0) or 0)))
                oid = str(c.offer_id)
                accepted_offers_checked += 1
                frag_admitted += 1
                if nid in seen_nodes:
                    _fail(OracleDivergence(
                        kind="duplicate_contributor",
                        fragment_id=fid, version=v,
                        expected="unique node_id per round", actual=f"duplicate node_id={nid}",
                        offer_id=oid, node_id=nid,
                    ))
                seen_nodes.add(nid)
                if guard_policy is not None and rec.kind == _KIND_UPDATE:
                    guard_accepted.setdefault(nid, {}).setdefault(fid, set()).add(v)
                if oid in fault_offers:
                    fault_offers_accepted += 1
                    _fail(OracleDivergence(
                        kind="fault_offer_accepted",
                        fragment_id=fid, version=v,
                        expected="rejected", actual="accepted",
                        offer_id=oid, node_id=nid,
                        detail=f"fault offer {oid} ({sub_by_offer[oid].get('fault_mode')}) accepted",
                    ))
                sub = sub_by_offer.get(oid)
                if sub is None and oid in retained:
                    pass                                   # judged from the bytes the relays hold
                elif sub is None:
                    _fail(OracleDivergence(
                        kind="unknown_accepted_offer",
                        fragment_id=fid, version=v,
                        expected="offer present in learner submission log", actual=oid,
                        offer_id=oid, node_id=nid,
                    ))
                else:
                    if int(sub["fragment_id"]) != fid or int(sub["node_id"]) != nid or int(sub["incarnation"]) != int(c.incarnation):
                        _fail(OracleDivergence(
                            kind="submission_identity_mismatch",
                            fragment_id=fid, version=v,
                            expected=f"f={sub['fragment_id']} n={sub['node_id']} inc={sub['incarnation']}",
                            actual=f"f={fid} n={nid} inc={c.incarnation}",
                            offer_id=oid, node_id=nid,
                        ))
                    if "c_steps" in sub and int(sub["c_steps"]) != int(c.c_steps):
                        _fail(OracleDivergence(
                            kind="submission_steps_mismatch",
                            fragment_id=fid, version=v,
                            expected=str(sub["c_steps"]), actual=str(c.c_steps),
                            offer_id=oid, node_id=nid,
                        ))
                    if "c_tokens" in sub and int(sub["c_tokens"]) != int(c.c_tokens):
                        _fail(OracleDivergence(
                            kind="submission_tokens_mismatch",
                            fragment_id=fid, version=v,
                            expected=str(sub["c_tokens"]), actual=str(c.c_tokens),
                            offer_id=oid, node_id=nid,
                        ))
                    if not lay.is_router_fragment and rec.kind == _KIND_UPDATE:
                        role_w = 1.0 if (nid in owner_set or bool(sub.get("is_owner"))) else float(policy.learner_weight)
                        exp_w = _spec_contributor_weight(
                            int(sub.get("c_tokens", c.c_tokens)),
                            int(sub.get("c_steps", c.c_steps)),
                            role_w,
                            policy.weight_quality_exp,
                        )
                        if guard_policy is not None:
                            # The guards only ever lower a weight; the exact value is judged in the
                            # replay below, where the offers are rebuilt.
                            weight_bad = not (0.0 < float(c.weight) <= exp_w * (1.0 + 1e-6) + 1e-6)
                        else:
                            weight_bad = abs(float(c.weight) - exp_w) > max(1e-6, 1e-6 * abs(exp_w))
                        if weight_bad:
                            _fail(OracleDivergence(
                                kind="contributor_weight_mismatch",
                                fragment_id=fid, version=v,
                                expected=f"{exp_w:.6f}", actual=f"{float(c.weight):.6f}",
                                offer_id=oid, node_id=nid,
                            ))

            expected_prev = str(rec.digest)
            authoritative_digests[(fid, v)] = str(rec.digest)
            expected_v = v + 1

        per_fragment[fid] = {
            "classes": list(lay.classes),
            "numel": int(lay.numel),
            "max_version": int(recs[-1].version) if recs else 0,
            "updates": frag_updates,
            "noops": frag_noops,
            "admitted_offers": frag_admitted,
            "replay_ok": False,
        }

    # 2. Cross-check learners' signed receipts against home records
    learner_receipts_checked = 0
    for rcpt in learner_receipts:
        learner_receipts_checked += 1
        fid = int(rcpt["fragment_id"])
        v = int(rcpt["version"])
        rec = authoritative_records.get((fid, v))
        if rec is None:
            _fail(OracleDivergence(
                kind="receipt_missing_from_home",
                fragment_id=fid, version=v,
                expected="record present on relay/home", actual="absent",
            ))
            continue
        if str(rcpt.get("digest", "")) != str(rec.digest) or str(rcpt.get("blob_cid", "")) != str(rec.blob_cid):
            _fail(OracleDivergence(
                kind="receipt_digest_mismatch",
                fragment_id=fid, version=v,
                expected=f"{rec.digest}|{rec.blob_cid}",
                actual=f"{rcpt.get('digest')}|{rcpt.get('blob_cid')}",
            ))
        rcpt_oids = sorted(str(x) for x in (rcpt.get("accepted_offer_ids") or ()))
        home_oids = sorted(str(c.offer_id) for c in rec.contributors if c.disposition == _ACCEPTED)
        if rcpt_oids != home_oids:
            _fail(OracleDivergence(
                kind="receipt_contributors_mismatch",
                fragment_id=fid, version=v,
                expected=json.dumps(home_oids), actual=json.dumps(rcpt_oids),
            ))
        rproof = rcpt.get("proof")
        if isinstance(rproof, Mapping) and home_pubkeys:
            ok_sig, why_sig = _verify_home_record_proof(
                run_id=run_id,
                run_epoch=int(rec.run_epoch),
                fragment_id=fid,
                version=v,
                prev_digest=str(rec.prev_digest),
                digest=str(rec.digest),
                blob_cid=str(rec.blob_cid),
                kind=str(rec.kind),
                proof=rproof,
                home_pubkeys=home_pubkeys,
            )
            if not ok_sig:
                _fail(OracleDivergence(
                    kind="invalid_learner_receipt_signature",
                    fragment_id=fid, version=v,
                    expected="valid Ed25519 home signature", actual=why_sig,
                ))

    # 3. Independent pure-NumPy replay from genesis pub_XXX.bf16
    target_replay = (
        sorted(set(int(f) for f in replay_fragments if int(f) in layouts))
        if replay_fragments is not None
        else sorted(layouts)
    )
    replay_verified = 0
    gdir = Path(genesis_dir)
    pub_files = man.get("pub_files") or {}

    for fid in target_replay:
        recs = sorted(records_by_fragment.get(fid, ()), key=lambda r: int(r.version))
        if not recs:
            continue
        lay = layouts[fid]
        pub_path = gdir / str(pub_files.get(str(fid), f"pub_{fid:03d}.bf16"))
        machine = _IndependentFragmentMachine(layout=lay, pub_raw=pub_path.read_bytes(), policy=policy)
        if machine.digest != genesis_digests[fid]:
            _fail(OracleDivergence(
                kind="genesis_digest_mismatch",
                fragment_id=fid, version=0,
                expected=genesis_digests[fid], actual=machine.digest,
            ))
            continue

        frag_ok = True

        def _offer(c: Any, rec: Any) -> dict[str, Any] | None:
            """The offer behind one contributor row, as sent: from the bytes the relays hold when given,
            else rebuilt from the learner's submission entry. None (with a divergence) when neither is
            possible or the bytes are not the ones the offer names."""
            oid = str(c.offer_id)
            kept = retained.get(oid)
            if c.disposition == _ACCEPTED and oid not in learner_sig_seen:
                learner_sig_seen.add(oid)
                if kept is not None and kept.get("auth") is not None:
                    ok_l, why_l = _verify_learner_offer_signature(run_id=run_id, fragment_id=fid, offer_id=oid, kept=kept)
                    if ok_l:
                        learner_sig_counts[why_l] = learner_sig_counts.get(why_l, 0) + 1
                    else:
                        _fail(OracleDivergence(
                            kind="invalid_learner_signature", fragment_id=fid, version=int(rec.version),
                            expected="the learner's signature over this offer as the relays hold it", actual=why_l,
                            offer_id=oid, node_id=int(c.node_id),
                        ))
                elif require_learner_signatures:
                    _fail(OracleDivergence(
                        kind="missing_learner_signature", fragment_id=fid, version=int(rec.version),
                        expected="the accepted offer retained with its learner's node-auth header", actual="absent",
                        offer_id=oid, node_id=int(c.node_id),
                    ))
            if kept is not None:
                pk: dict[str, tuple[bytes, bytes, float, float]] = {}
                for cls_name, lane in (kept.get("lanes") or {}).items():
                    fb, db = bytes(lane.get("fresh") or b""), bytes(lane.get("debt") or b"")
                    for what, raw in (("fresh", fb), ("debt", db)):
                        want = lane.get(what + "_cid")
                        if want and raw and _cid_of(raw) != str(want):
                            _fail(OracleDivergence(
                                kind="retained_offer_cid_mismatch", fragment_id=fid, version=int(rec.version),
                                expected=str(want), actual=_cid_of(raw), offer_id=oid, node_id=int(c.node_id),
                            ))
                            return None
                    pk[str(cls_name)] = (fb, db, float(lane.get("g_norm", 0.0)), float(lane.get("e_norm", 0.0)))
                return {"packets": pk, "node_id": int(kept.get("node_id", c.node_id)),
                        "c_tokens": int(kept.get("c_tokens", c.c_tokens)), "c_steps": int(kept.get("c_steps", c.c_steps)),
                        "density": float(kept.get("density", 0.125)), "is_owner": bool(kept.get("is_owner", False)),
                        "grant_ids": tuple(kept.get("grant_ids") or ())}
            sub = sub_by_offer.get(oid)
            if sub is None:
                return None
            rebuilt = build_trunk_offer(
                seed=int(sub.get("seed", seed)),
                participant_id=str(sub["participant_id"]),
                node_id=int(sub["node_id"]),
                incarnation=int(sub["incarnation"]),
                step=int(sub["step"]),
                layout=lay,
                run_epoch=int(rec.run_epoch),
                term=int(sub.get("term", rec.term)),
                version=int(sub["version"]),
                base_digest=str(sub.get("base_digest", rec.prev_digest)),
                steps_in_window=int(sub.get("c_steps", c.c_steps)),
                tokens_in_window=int(sub.get("c_tokens", c.c_tokens)),
                density=float(sub.get("density", 0.125)),
                debt_density_ratio=float(sub.get("debt_density_ratio", 0.0)),
                step_s=float(sub.get("step_s", c.step_s)),
                density_epoch=int(sub.get("density_epoch", -1)),
                nominal_tokens_per_step=int(sub.get("nominal_tokens_per_step", 0)),
                nominal_sequence=int(sub.get("nominal_sequence", 0)),
                **({"content_key": str(sub["content_key"])} if sub.get("content_key") else {}),
                **({"objective_bias": float(sub["objective_bias"])} if sub.get("objective_bias") else {}),
                **({"canonical": True} if sub.get("canonical") else {}),
            )
            pk = {}
            for lp in rebuilt.envelope.lanes:
                fb = rebuilt.packets.get((lp.cls, "fresh"), b"")
                db = rebuilt.packets.get((lp.cls, "debt"), b"")
                exp_lc = (sub.get("lane_cids") or {}).get(lp.cls) or {}
                if exp_lc.get("fresh") and _cid_of(fb) != exp_lc["fresh"]:
                    _fail(OracleDivergence(
                        kind="packet_reconstruct_cid_mismatch",
                        fragment_id=fid, version=int(rec.version),
                        expected=str(exp_lc["fresh"]), actual=_cid_of(fb),
                        offer_id=oid, node_id=int(sub["node_id"]),
                    ))
                    return None
                pk[lp.cls] = (fb, db, float(lp.g_norm), float(lp.e_norm))
            return {"packets": pk, "node_id": int(sub["node_id"]),
                    "c_tokens": int(sub.get("c_tokens", c.c_tokens)), "c_steps": int(sub.get("c_steps", c.c_steps)),
                    "density": float(sub.get("density", 0.125)), "is_owner": bool(sub.get("is_owner", False)),
                    "grant_ids": tuple(sub.get("grant_ids") or ())}

        def _cohort_rows(rec: Any) -> list[dict[str, Any]] | None:
            """Accepted contributors and, under the sealed guards, the ones a guard refused inside the
            merge: the cohort the guards screened. None when an offer cannot be had."""
            out: list[dict[str, Any]] = []
            cited: dict[str, str] = {}
            for c in sorted(rec.contributors, key=lambda x: int(x.node_id)):
                reason = guard_reason_of(c.disposition)
                accepted = c.disposition == _ACCEPTED
                kind_r = guard_reason_kind(reason)
                if (not accepted and guard_policy is not None and guard_ledger is not None and not lay.is_router_fragment
                        and kind_r in _GUARD_INTAKE_RECOMPUTED and guard_ledger.is_verified_kind(kind_r, fid)):
                    # refused when it arrived, for a reason in the offer's own numbers: recomputed here
                    offer_i = _offer(c, rec)
                    if offer_i is None:
                        _fail(OracleDivergence(
                            kind="guard_refusal_not_checkable", fragment_id=fid, version=int(rec.version),
                            expected="the refused offer's bytes (retained by the relays or rebuilt)", actual="absent",
                            offer_id=str(c.offer_id), node_id=int(c.node_id)))
                    elif not _guard_intake_refusal_holds(guard_policy, lay, kind_r, offer_i["packets"], int(offer_i["c_steps"])):
                        _fail(OracleDivergence(
                            kind="guard_unexpected_reject", fragment_id=fid, version=int(rec.version),
                            expected="admitted: the offer is inside the sealed bound this refusal names", actual=f"refused: {reason}",
                            offer_id=str(c.offer_id), node_id=int(c.node_id)))
                    else:
                        guard_notes["refusals_at_arrival_recomputed"] = guard_notes.get("refusals_at_arrival_recomputed", 0) + 1
                if not accepted and not (guard_policy is not None and guard_reason_is_cohort_stage(reason)):
                    continue
                offer = _offer(c, rec)
                if offer is None:
                    if accepted:
                        return None
                    guard_notes["guard_refusals_without_the_offer_bytes"] = guard_notes.get("guard_refusals_without_the_offer_bytes", 0) + 1
                    _fail(OracleDivergence(
                        kind="guard_refusal_not_checkable", fragment_id=fid, version=int(rec.version),
                        expected="the refused offer's bytes (retained by the relays or rebuilt)", actual="absent",
                        offer_id=str(c.offer_id), node_id=int(c.node_id),
                    ))
                    continue
                role_w = 1.0 if (int(offer["node_id"]) in owner_set or offer["is_owner"]) else float(policy.learner_weight)
                tokens, steps = int(offer["c_tokens"]), int(offer["c_steps"])
                row = {
                    "node_id": int(offer["node_id"]), "offer_id": str(c.offer_id), "density": float(offer["density"]),
                    "packets": offer["packets"], "accepted": accepted, "rec_reason": reason,
                    "rec_weight": float(c.weight), "rec_per_class": c.per_class, "grant_refusal": "", "grant_order": 0,
                }
                w_i = _spec_contributor_weight(tokens, steps, role_w, policy.weight_quality_exp)
                if grant_book is not None and not lay.is_router_fragment:
                    why, a_tok, a_steps, order = grant_book.judge(
                        int(offer["node_id"]), fid, offer["grant_ids"], tokens, steps, cited, str(c.offer_id))
                    if reason.startswith("guard_retry_") and guard_reason_kind(reason) in _GUARD_RETRY_RECOMPUTED \
                            and guard_reason_kind(why) != guard_reason_kind(reason):
                        # a retry refusal whose cause is in the offer (no grant cited) or in the data authority's
                        # records (the cited grant is not there): the cause must be there
                        _fail(OracleDivergence(
                            kind="guard_grant_mismatch", fragment_id=fid, version=int(rec.version),
                            expected=(why or "the offer's grants are in the data authority's records"), actual=reason,
                            offer_id=str(c.offer_id), node_id=int(c.node_id),
                        ))
                    if why.startswith("guard_retry_"):
                        # the store's state at the moment of the round is not in the chain: as recorded
                        if not reason.startswith("guard_retry_"):
                            _fail(OracleDivergence(
                                kind="guard_grant_mismatch", fragment_id=fid, version=int(rec.version),
                                expected=why, actual=("accepted" if accepted else reason),
                                offer_id=str(c.offer_id), node_id=int(c.node_id),
                            ))
                    elif why:
                        row["grant_refusal"], row["grant_at_intake"] = why, (a_tok == 0)
                    else:
                        # the weight follows the data authority's record, not the learner's claim
                        w_i = _spec_contributor_weight(a_tok, a_steps, role_w, policy.weight_quality_exp)
                        w_claim = _spec_contributor_weight(tokens, max(1, steps), 1.0, 1.0)
                        w_auth = _spec_contributor_weight(a_tok, max(1, a_steps), 1.0, 1.0)
                        if w_claim > 0.0 and w_auth < w_claim:
                            w_i = w_i * (w_auth / w_claim)
                        row["grant_order"] = order
                        row["grant_ids"] = tuple(offer["grant_ids"])
                row["weight"] = row["w0"] = w_i
                out.append(row)
            return out

        for rec in recs:
            v = int(rec.version)
            if rec.kind != _KIND_UPDATE:
                # a NOOP leaves the state as it was and names no blob
                if str(rec.digest) != machine.digest or str(rec.blob_cid or ""):
                    frag_ok = False
                    _fail(OracleDivergence(
                        kind="noop_changed_the_state", fragment_id=fid, version=v,
                        expected=machine.digest, actual=f"{rec.digest} blob {rec.blob_cid!r}",
                    ))
                    break
                if guard_policy is not None and not guard_policy.not_modelled:
                    n_rows = _cohort_rows(rec) or []
                    if lay.is_router_fragment:
                        g_key = (fid, ROUTER_AVG_FAMILY)
                        if g_key not in guard_baselines:
                            guard_baselines[g_key] = _GuardNormBaseline(guard_policy, guard_policy.norm_prior(ROUTER_AVG_FAMILY))
                        vals_n = [_decode_router_snapshot_raw(r["packets"][ROUTER_AVG_FAMILY][0])[1].astype(np.float32, copy=False)
                                  for r in n_rows if ROUTER_AVG_FAMILY in r["packets"]]
                        if vals_n:
                            value_n, kept_n, _norms_n, _sh_n = _guard_router_mean(machine.pub_f32, vals_n, guard_baselines[g_key], guard_policy)
                            if value_n is not None:
                                _fail(OracleDivergence(
                                    kind="guard_unexpected_reject", fragment_id=fid, version=v,
                                    expected=f"{sum(1 for k in kept_n if k)} router snapshots kept by the sealed guards",
                                    actual="a NOOP in which every snapshot is refused",
                                ))
                            else:
                                guard_baselines[g_key].all_refused([_f64_norm(x - machine.pub_f32) for x in vals_n])
                    elif n_rows:
                        _guard_noop_round(gp=guard_policy, policy=policy, layout=lay, fragment_id=fid, rows=n_rows,
                                          baselines=guard_baselines)
                continue
            rows = _cohort_rows(rec)
            if rows is None:
                frag_ok = False
                break
            if lay.is_router_fragment:
                _r_mode_why = router_publication_mode_divergence(sealed_policy, rec.stats)
                if _r_mode_why:
                    # the router's additive rule is the sealed run object's to say, never the record's
                    _fail(OracleDivergence(
                        kind="publication_mode_not_sealed", fragment_id=fid, version=v,
                        expected="the router publication mode the run sealed", actual=_r_mode_why,
                    ))
                try:
                    if guard_policy is not None:
                        g_key = (fid, ROUTER_AVG_FAMILY)
                        if g_key not in guard_baselines:
                            guard_baselines[g_key] = _GuardNormBaseline(guard_policy, guard_policy.norm_prior(ROUTER_AVG_FAMILY))
                        # every snapshot the guards screened, kept or refused: which they keep is recomputed
                        cohort_r = []
                        for r in rows:
                            if ROUTER_AVG_FAMILY not in r["packets"]:
                                continue
                            if str(r.get("rec_reason") or "").startswith(_GUARD_UNVERIFIABLE_PREFIXES):
                                # refused for its sender's standing: not a snapshot the guards screened
                                key_n = "refusals_taken_from_the_record:" + str(r["rec_reason"])
                                guard_notes[key_n] = guard_notes.get(key_n, 0) + 1
                                if str(r["rec_reason"]).startswith("guard_quarantined") and ledger_index is not None:
                                    # the recorded ledger is read inside a trunk merge only: no router snapshot is refused for standing
                                    _fail(OracleDivergence(
                                        kind="guard_unexpected_reject", fragment_id=fid, version=v,
                                        expected="no quarantine refusal of a router snapshot (update_guards.recorded_ledger)",
                                        actual=str(r["rec_reason"]), offer_id=str(r["offer_id"]), node_id=int(r["node_id"])))
                                elif str(r["rec_reason"]).startswith("guard_quarantined") and not guard_ledger.can_quarantine(int(r["node_id"]), fid, v):
                                    n_q, r_q = guard_ledger.support(int(r["node_id"]), fid, v)
                                    _fail(OracleDivergence(
                                        kind="guard_unexpected_reject", fragment_id=fid, version=v,
                                        expected=f"at least {max(2, guard_policy.quarantine_after_rejections)} verified guard refusals of this identity in two rounds",
                                        actual=f"{n_q} in {r_q} rounds", offer_id=str(r["offer_id"]), node_id=int(r["node_id"]),
                                        detail="refused as quarantined (router snapshot)"))
                                continue
                            cohort_r.append(r)
                        exp_dig, g_kept = machine.step_router_avg_guarded(
                            [(int(r["node_id"]), r["packets"][ROUTER_AVG_FAMILY][0]) for r in cohort_r],
                            guard_baselines[g_key], guard_policy)
                        for r in cohort_r:
                            keep = int(r["node_id"]) in g_kept
                            if keep != bool(r["accepted"]):
                                _fail(OracleDivergence(
                                    kind=("guard_unexpected_reject" if keep else "guard_expected_reject"),
                                    fragment_id=fid, version=v,
                                    expected=("kept" if keep else "refused") + " by the sealed guards (router snapshot)",
                                    actual=("accepted" if r["accepted"] else f"refused: {r['rec_reason']}"),
                                    offer_id=str(r["offer_id"]), node_id=int(r["node_id"]),
                                ))
                    else:
                        exp_dig = machine.step_router_avg(
                            [(int(r["node_id"]), r["packets"][ROUTER_AVG_FAMILY][0]) for r in rows])
                except Exception as exc:
                    frag_ok = False
                    _fail(OracleDivergence(
                        kind="independent_replay_exception",
                        fragment_id=fid, version=v,
                        expected=str(rec.digest), actual=f"exception: {exc}",
                    ))
                    break
                if exp_dig != str(rec.digest):
                    frag_ok = False
                    _fail(OracleDivergence(
                        kind="independent_digest_divergence",
                        fragment_id=fid, version=v,
                        expected=exp_dig, actual=str(rec.digest),
                        detail=f"independent router_avg digest {exp_dig} != home {rec.digest}",
                    ))
                    break
            else:
                contribs_in = rows
                guard_evidence: dict[str, tuple[int, float]] | None = None
                if guard_policy is not None and not guard_policy.not_modelled:
                    judged = _guard_recompute_round(
                        gp=guard_policy, policy=policy, layout=lay, fragment_id=fid, version=v, rows=rows,
                        baselines=guard_baselines, accepted_index=guard_accepted, rejection_counts=guard_ledger,
                        dup_history=guard_dup_history, notes=guard_notes, fail=_fail,
                        recorded_stats=(rec.stats if isinstance(rec.stats, Mapping) else None),
                        ramp_history=guard_ramp_hist, term=int(getattr(rec, "term", 0) or 0),
                        derived=((lambda nid_d, _f=fid, _v=v: ledger_index.read(_f, _v, nid_d)) if ledger_index is not None else None),
                    )
                    # The replay folds what THIS checker computed: who is in, each weight, clip scale and
                    # lane norm. The cohort evidence is the record's once judged admissible (see there).
                    contribs_in = judged["accepted"]
                    guard_evidence = judged["evidence"]
                    if grant_book is not None:
                        for g_row in contribs_in:
                            for gid in g_row.get("grant_ids", ()):
                                grant_book.consumed.add((str(gid), int(fid)))
                elif guard_policy is not None:
                    contribs_in = [r for r in rows if r["accepted"]]
                    for g_row in contribs_in:
                        g_row["ev_weight"] = g_row["w0"]
                        g_row["weight"] = g_row["rec_weight"]
                w_full = float(rec.stats.get("w_full", 0.0)) if isinstance(rec.stats, Mapping) else 0.0
                min_eff = (
                    int(rec.stats["cohort.min_eff"])
                    if isinstance(rec.stats, Mapping) and "cohort.min_eff" in rec.stats
                    else int(policy.min_cohort)
                )
                mode_why = publication_mode_divergence(sealed_policy, rec.stats)
                if mode_why:
                    # the mode is the sealed run object's to say: the replay below still shows what the bytes say
                    _fail(OracleDivergence(
                        kind="publication_mode_not_sealed", fragment_id=fid, version=v,
                        expected="the publication mode the run sealed", actual=mode_why,
                    ))
                try:
                    exp_dig, _s_debt = machine.step_regular(
                        version=v,
                        contributors=contribs_in,
                        w_full=w_full,
                        min_cohort_eff=min_eff,
                        cohort_evidence=guard_evidence,
                        additive=_additive_of_record(rec.stats),
                        remainder_shift=remainder_shift_of_record(rec.stats),
                    )
                except Exception as exc:
                    frag_ok = False
                    _fail(OracleDivergence(
                        kind="independent_replay_exception",
                        fragment_id=fid, version=v,
                        expected=str(rec.digest), actual=f"exception: {exc}",
                    ))
                    break
                if exp_dig != str(rec.digest):
                    frag_ok = False
                    first_oid = contribs_in[0]["offer_id"] if contribs_in else ""
                    first_nid = contribs_in[0]["node_id"] if contribs_in else 0
                    _fail(OracleDivergence(
                        kind="independent_digest_divergence",
                        fragment_id=fid, version=v,
                        expected=exp_dig, actual=str(rec.digest),
                        offer_id=first_oid, node_id=first_nid,
                        detail=f"independent merge/outer/publish digest {exp_dig} != home {rec.digest}",
                    ))
                    break

        if state_out is not None:
            state_out[int(fid)] = {
                "u": {c: cs_.u.copy() for c, cs_ in getattr(machine, "cls_state", {}).items()},
                "residual": np.array(getattr(machine, "residual", np.zeros(0, dtype=np.float32)), dtype=np.float32, copy=True),
                "pub": machine.pub_f32.copy(), "digest": machine.digest,
            }
        if frag_ok:
            replay_verified += 1
            per_fragment[fid]["replay_ok"] = True

    # 3b. Every offer a relay acknowledged is in the record of the version it was sent for (accepted or
    #     refused with a reason), unless that version was never committed: a home cannot leave one out.
    acknowledged_checked = 0
    max_v = {fid: int(info.get("max_version", 0)) for fid, info in per_fragment.items()}
    seen_ack: set[str] = set()
    for ack in acknowledged_offers:
        oid = str(ack["offer_id"])
        if oid in seen_ack or str(ack.get("fault_mode", "none")) != "none":
            continue
        seen_ack.add(oid)
        a_fid, target_v = int(ack["fragment_id"]), int(ack["version"]) + 1
        a_rec = authoritative_records.get((a_fid, target_v))
        if a_rec is None or bool(ack.get("acked_after_target_committed", False)):
            continue
        acknowledged_checked += 1
        if not any(str(c.offer_id) == oid for c in a_rec.contributors):
            _fail(OracleDivergence(
                kind="dropped_acknowledged_offer", fragment_id=a_fid, version=target_v,
                expected=f"offer {oid} among the contributors of version {target_v}", actual="absent from the record",
                offer_id=oid, node_id=int(ack.get("node_id", 0)),
            ))

    # 4. Check every learner install journal entry
    learner_installs_checked = 0
    for entry in install_journals:
        learner_installs_checked += 1
        fid = int(entry["fragment_id"])
        v = int(entry["version"])
        dig = str(entry["digest"])
        auth_dig = authoritative_digests.get((fid, v))
        if auth_dig is None:
            _fail(OracleDivergence(
                kind="unknown_installed_version",
                fragment_id=fid, version=v,
                expected="known authoritative version", actual=f"v={v} digest={dig}",
            ))
        elif dig != auth_dig:
            _fail(OracleDivergence(
                kind="learner_digest_mismatch",
                fragment_id=fid, version=v,
                expected=auth_dig, actual=dig,
            ))

    # 5. Expert fold verification
    expert_folds_checked = 0
    for raw in expert_payloads:
        expert_folds_checked += 1
        try:
            verify_expert_fold_payload(raw, expected_seed=seed)
        except Exception as exc:
            _fail(OracleDivergence(
                kind="expert_fold_mismatch",
                fragment_id=-1, version=0,
                expected="deterministic MEXP1 match", actual=str(exc),
            ))

    # 5b. Refusals this checker could not verify: reported per identity, and limited.
    unverified_summary: dict[str, Any] = {}
    if guard_ledger is not None:
        unverified_summary, over_rows = guard_ledger.judge_unverified(
            max_unverified_counted_refusals, max_unverified_refusal_rate, max_unverified_uncounted_refusals)
        for nid_s, expected_s, actual_s in over_rows:
            _fail(OracleDivergence(
                kind="guard_unverified_refusals_over_the_limit", fragment_id=-1, version=0, expected=expected_s, actual=actual_s,
                node_id=nid_s, detail="refusals accepted unverified: they cost the identity its offers and, in the home's own ledger, its standing",
            ))
        unverified_summary["recorded_ledger"] = ledger_index is not None
        if ledger_index is not None:
            unverified_summary["reference_strikes_named_in_records"] = dict(sorted(ledger_index.reference.items()))

    zero_frags = sorted(fid for fid, info in per_fragment.items() if int(info["updates"]) == 0)
    advancing = len(layouts) - len(zero_frags)
    if require_all_fragments_advancing and zero_frags:
        _fail(OracleDivergence(
            kind="fragments_not_advancing",
            fragment_id=zero_frags[0], version=0,
            expected="all fragments advancing (>=1 UPDATE)",
            actual=f"zero-update fragments: {zero_frags}",
        ))

    return IndependentOracleReport(
        exact=(len(divergences) == 0),
        fragments_total=len(layouts),
        fragments_advancing=advancing,
        fragments_zero_version=zero_frags,
        replay_verified_fragments=replay_verified,
        versions_checked=versions_checked,
        updates_checked=updates_checked,
        noops_checked=noops_checked,
        accepted_offers_checked=accepted_offers_checked,
        fault_offers_submitted=len(fault_offers),
        fault_offers_accepted=fault_offers_accepted,
        home_proofs_verified=home_proofs_verified,
        home_record_signatures_verified=home_record_signatures_verified,
        home_record_signatures_not_verified=home_record_signatures_not_verified,
        learner_signatures_verified=sum(learner_sig_counts.values()),
        learner_signatures_binding_scalars=int(learner_sig_counts.get("scalars_bound", 0)),
        halt_resume_sealed=_op_raw is not None,
        halt_stops_checked=halt_stops_checked,
        halt_resumes_verified=halt_resumes_verified,
        learner_receipts_checked=learner_receipts_checked,
        learner_installs_checked=learner_installs_checked,
        expert_folds_checked=expert_folds_checked,
        per_fragment=per_fragment,
        first_divergence=divergences[0] if divergences else None,
        divergences=divergences,
        guard_notes=dict(sorted(guard_notes.items())),
        acknowledged_offers_checked=acknowledged_checked,
        unverified_refusals=unverified_summary,
    )
