"""The PROOF policy that accepts ONE ad hoc signed Mac application (no Developer ID exists yet): the sealed
key ``attestation.mac.proof_adhoc_cdhash``. With it, class enclave-key can be exercised end to end on a
development Mac; without it an ad hoc build is refused ``mac_team_id`` as before. The key cannot ride into a
production launch, cannot be combined with the platform attestation, and accepts exactly one code directory
hash that must also be in the signed release's code identity.

What the class then means is stated where it is sealed: an enclave key and a code directory hash that the
EVIDENCE states; nothing of Apple vouches for an ad hoc build.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from mesh.control import attestation as A  # noqa: E402
from mesh.control import attestation_backends as B  # noqa: E402
from mesh.wire.status import DynError  # noqa: E402

CDHASH = "ab" * 20
QUAL = b"\x07" * 32


def _policy(mac: dict) -> dict:
    return {"v": 1, "enabled": True, "renewal_period_ms": 60_000, "renewal_grace_ms": 30_000, "challenge_ttl_ms": 60_000,
            "release_keys": {"k": 1, "keys": [b"\x01" * 32]},
            "classes": {A.CLASS_ENCLAVE_KEY: A.default_class_row()}, "mac": mac}


def _evidence(key, *, team: str, cdhash: str) -> bytes:
    pub = key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    sig = key.sign(A.DOMAIN_MAC + QUAL, ec.ECDSA(hashes.SHA256()))
    return json.dumps({"format": B.MAC_EVIDENCE_FORMAT, "se_key": {"public_x963": base64.b64encode(pub).decode()},
                       "signature": base64.b64encode(sig).decode(),
                       "code": {"team_id": team, "bundle_id": "ai.chutes.mesh.learner", "cdhash": cdhash}}).encode()


class _Releases:
    def __init__(self, cdhashes):
        self.cdhashes = cdhashes

    def get(self, _release):
        return {"mac_identity": {"cdhashes": self.cdhashes, "signing_class": "adhoc", "team_id": ""}, "manifest": {}}


def _ctx(mac: dict, cdhashes=(CDHASH,)):
    return B.Context(run_object={}, policy={"mac": mac}, qualifying=QUAL, release=b"\x11" * 32,
                     releases=_Releases(list(cdhashes)), now_ms=1_800_000_000_000)


PROOF = {"team_id": A.MAC_NO_TEAM, "require_platform_attestation": False, A.MAC_PROOF_ADHOC: CDHASH}


def test_the_proof_policy_validates_and_admits_exactly_the_sealed_ad_hoc_build():
    A.validate_policy(_policy(dict(PROOF)), {"release_pins": {}})
    key = ec.generate_private_key(ec.SECP256R1())
    dev, k2, _state = B.MacBackend().verify_admission(_evidence(key, team="", cdhash=CDHASH), _ctx(PROOF))
    assert dev == k2 and len(dev) == 32


@pytest.mark.parametrize("team,cdhash,cdhashes,reason", [
    ("", "cd" * 20, (CDHASH, "cd" * 20), "mac_code_identity"),      # another ad hoc build, even one of the release's
    ("TEAM123456", CDHASH, (CDHASH,), "mac_team_id"),               # a build that names a Team is not this policy's
    ("", CDHASH, ("ee" * 20,), "mac_code_identity"),                # the sealed hash is not in the signed release's identity
])
def test_anything_else_is_refused_by_name(team, cdhash, cdhashes, reason):
    key = ec.generate_private_key(ec.SECP256R1())
    with pytest.raises(B.AttestationRefused) as e:
        B.MacBackend().verify_admission(_evidence(key, team=team, cdhash=cdhash), _ctx(PROOF, cdhashes))
    assert e.value.reason == reason


def test_the_proof_policy_does_not_judge_the_platform_attestation_an_ad_hoc_build_sends(monkeypatch):
    """Found by the first run of the real application: its evidence carries the platform's attestation part
    (the application always sends one); the installed verifier refused it (mac_adhoc_identity) although the
    sealed proof policy requires none."""
    def refuse(doc, qualifying, ctx):
        raise B.AttestationRefused("mac_adhoc_identity", "this release is ad hoc signed")
    monkeypatch.setattr(B.MacBackend, "PLATFORM_ATTESTATION_VERIFIER", staticmethod(refuse))
    key = ec.generate_private_key(ec.SECP256R1())
    ev = json.loads(_evidence(key, team="", cdhash=CDHASH))
    ev["platform_attestation"] = {"format": "mesh-mac-platform-v1", "app_attest": {"supported": False}}
    dev, _k, state = B.MacBackend().verify_admission(json.dumps(ev).encode(), _ctx(PROOF))
    assert len(dev) == 32 and state == A.ZERO32
    # and WITHOUT the proof key the platform verifier still judges (and here refuses)
    with pytest.raises(B.AttestationRefused):
        B.MacBackend().verify_admission(json.dumps(dict(ev, code={"team_id": "TEAM123456", "bundle_id": "x", "cdhash": CDHASH})).encode(),
                                        _ctx({"team_id": "TEAM123456", "require_platform_attestation": False}))


def test_without_the_key_an_ad_hoc_build_is_refused_as_before():
    key = ec.generate_private_key(ec.SECP256R1())
    with pytest.raises(B.AttestationRefused) as e:
        B.MacBackend().verify_admission(_evidence(key, team="", cdhash=CDHASH),
                                        _ctx({"team_id": "TEAM123456", "require_platform_attestation": False}))
    assert e.value.reason == "mac_team_id"


@pytest.mark.parametrize("mac,ro", [
    (dict(PROOF, require_platform_attestation=True), {}),            # never together with Apple's attestation
    (dict(PROOF, team_id="TEAM123456"), {}),                         # a Team beside it would read as a Team's policy
    (dict(PROOF, **{A.MAC_PROOF_ADHOC: "AB" * 20}), {}),             # one hash, lowercase hex
    (dict(PROOF, **{A.MAC_PROOF_ADHOC: [CDHASH]}), {}),
    (dict(PROOF), {"production_launch": True}),                      # never in a production launch
    ({"team_id": A.MAC_NO_TEAM, "require_platform_attestation": False}, {}),   # the marker alone names no Team
])
def test_the_seal_refuses_the_key_outside_a_proof(mac, ro):
    with pytest.raises(DynError):
        A.validate_policy(_policy(mac), ro)


def test_the_key_sits_inside_a_proof_only_row():
    """The key is a member of ``attestation.mac``, whose policy row is PROOF-ONLY; the seal additionally
    refuses it in a production launch whatever that row becomes (the test above)."""
    import dataclasses

    from mesh.control import production_policy as PP
    row = PP.POLICY_TABLE["attestation.mac"]
    assert PP.PolicyClass.PROOF_ONLY in dataclasses.astuple(row)
