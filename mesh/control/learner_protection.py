"""The sealed ``learner_protection`` key: whether a learner must run the mesh protection library, and who
may be handed the per-release secret that library proves with.

    learner_protection = {
      "mode":             "required" | "preferred" | "off",
      "classes_required": [protection classes],   what the library must report about ITSELF for its proofs
                                                  to count ("unprotected" | "virt" | "virt_packed"), sorted
      "secret_classes":   [attestation classes],  the attestation classes of the admission record to which a
                                                  relay may wrap the per-release library secret, sorted
      "syscall_filter":   "log" | "enforce"       OPTIONAL. The library's system-call filter in the learner's
                                                  processes (protect/seccomp/<platform>.allow, made from
                                                  recorded runs): "log" = a call outside the list is logged
                                                  by the kernel and goes through; "enforce" = it fails.
                                                  Absent: no filter is installed, as before the key existed.
    }

Absent (or mode "off"): nothing loads, nothing is asked, behaviour is that of a run without the key.
  preferred  a learner loads the library when its package ships one, else runs the Python fallback, which
             reports "unprotected" and sends NO runtime component; a runtime component that IS sent must
             verify (a claim that does not is refused by name, never ignored).
  required   every attestation class named in ``attestation.runtime_required`` must carry a runtime
             component at admission and prove with the release secret at each renewal.
The key needs the run to seal ``attestation`` (the secret is released against an admission record's class)
and ``release_pins`` (the library verifies the signed bundle manifest against them at start).

One sequence on every platform uses this key: ``mesh.participant.protect.start``.
"""
from __future__ import annotations

from typing import Any, Mapping

from mesh.wire.status import DynError, DynStatus as D

MODES = ("required", "preferred", "off")
PROTECTION_CLASSES = ("unprotected", "virt", "virt_packed")
POLICY_KEYS = ("mode", "classes_required", "secret_classes", "syscall_filter")
SYSCALL_FILTER_MODES = ("log", "enforce")


def _require(cond: bool, what: str) -> None:
    if not cond:
        raise DynError(D.REFUSED_POLICY, what)


HARDWARE_CLASSES = ("enclave-key", "measured-tpm")      # mesh.control.attestation: CLASS_ENCLAVE_KEY, CLASS_MEASURED_TPM


def validate_policy(policy: Any, run_object: Mapping[str, Any] | None = None) -> dict[str, Any]:
    _require(type(policy) is dict and set(policy) <= set(POLICY_KEYS) and "mode" in policy,
             "learner_protection must be {mode, classes_required, secret_classes[, syscall_filter]}")
    mode = policy["mode"]
    _require(mode in MODES, f"learner_protection.mode must be one of {MODES}")
    if mode == "off":
        _require(set(policy) == {"mode"}, "learner_protection with mode off carries nothing else")
        return {"mode": "off"}
    cr = policy.get("classes_required")
    _require(type(cr) is list and cr and cr == sorted(set(cr)) and all(c in PROTECTION_CLASSES for c in cr),
             "learner_protection.classes_required must be a sorted non-empty list of protection classes")
    sc = policy.get("secret_classes")
    _require(type(sc) is list and sc and sc == sorted(set(sc)) and all(type(c) is str for c in sc),
             "learner_protection.secret_classes must be a sorted non-empty list of attestation classes")
    # The library's commitment is signed by a key the library itself makes: alone it proves nothing about
    # what made it. The release secret goes only where a hardware root vouches for what runs.
    _require(all(c in HARDWARE_CLASSES for c in sc),
             f"learner_protection.secret_classes may name only classes with a hardware root {HARDWARE_CLASSES}: "
             "a software or unattested session can claim any protection class and would be handed the release's secret")
    if run_object is not None:
        att = run_object.get("attestation")
        _require(isinstance(att, Mapping) and bool(att.get("enabled")),
                 "learner_protection needs the run to seal attestation (the library secret is released against a class)")
        _require(all(c in att["classes"] for c in sc),
                 "learner_protection.secret_classes must be classes the sealed attestation block admits")
        _require(isinstance(run_object.get("release_pins"), Mapping),
                 "learner_protection needs the run to seal release_pins (the library verifies the signed manifest against them)")
        if mode == "required":
            _require(bool(att.get("runtime_required")),
                     "learner_protection required needs attestation.runtime_required to name the classes held to it")
    out = {"mode": mode, "classes_required": list(cr), "secret_classes": list(sc)}
    if "syscall_filter" in policy:
        _require(policy["syscall_filter"] in SYSCALL_FILTER_MODES,
                 f"learner_protection.syscall_filter must be one of {SYSCALL_FILTER_MODES} (absent: no filter)")
        out["syscall_filter"] = policy["syscall_filter"]
    return out


def optional(run_object: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The sealed policy, or None when the run does not seal the key or seals it off."""
    p = (run_object or {}).get("learner_protection") if isinstance(run_object, Mapping) else None
    if not isinstance(p, Mapping) or p.get("mode", "off") == "off":
        return None
    return dict(p)


def mode(run_object: Mapping[str, Any] | None) -> str:
    p = optional(run_object)
    return "off" if p is None else str(p["mode"])


def secret_may_be_released(run_object: Mapping[str, Any] | None, attestation_class: str) -> bool:
    """May a relay wrap the per-release library secret to a session admitted in this attestation class?"""
    p = optional(run_object)
    return p is not None and str(attestation_class) in p["secret_classes"]


def protection_class_counts(run_object: Mapping[str, Any] | None, protection_class: str) -> bool:
    """Does a library reporting this class about itself satisfy the sealed policy?"""
    p = optional(run_object)
    return p is not None and str(protection_class) in p["classes_required"]


def release_pins_json(run_object: Mapping[str, Any]) -> bytes:
    """The sealed release pins as the JSON the protection library and the release verifier read."""
    import json
    pins = run_object.get("release_pins")
    _require(isinstance(pins, Mapping), "the run does not seal release_pins")
    return json.dumps(pins, sort_keys=True, separators=(",", ":")).encode("utf-8")
