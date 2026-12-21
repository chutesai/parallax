"""The evidence answer's "no verdict" rule belongs to the attestation service, not to one coordinator class.

``CoordinatorAttestation`` serves the production admission coordinator AND the simulator's admission gateway
(``mesh/sim/validator_node.py``). c95cfe726 asked ``self.coord._signer_gave_no_verdict`` in the refusal path:
the gateway has no such method, and the two attack cases of the chain test got an ``AttributeError`` in place
of the validators' refusal (an unpublished measurement). The chain test
takes minutes and a kit; this file holds the same thing in a second.
"""
from __future__ import annotations

import inspect

from mesh.control import attestation_service as SVC


def test_what_counts_as_no_verdict():
    assert SVC.gave_no_verdict(None) is True                                           # the call failed or was late
    assert SVC.gave_no_verdict({"ok": False, "status": "RETRY_UNAVAILABLE"}) is True
    assert SVC.gave_no_verdict({"ok": False, "status": "RATE_LIMITED"}) is True
    assert SVC.gave_no_verdict({"ok": False, "error": "server busy"}) is True
    assert SVC.gave_no_verdict({"ok": True, "ref_b64": "x"}) is False                  # a verdict: verified
    assert SVC.gave_no_verdict({"ok": False, "reason": "tpm_quote_nonce"}) is False    # a verdict: refused
    assert SVC.gave_no_verdict({"ok": False, "status": "REFUSED_AUTH", "error": "attestation refused"}) is False


def test_the_evidence_path_asks_nothing_of_the_coordinator_object_but_its_fanout_and_its_validators():
    src = inspect.getsource(SVC.CoordinatorAttestation.evidence)
    assert "_signer_gave_no_verdict" not in src and "gave_no_verdict(body)" in src
    used = {name for name in ("_fanout", "vmap", "threshold", "validator_urls", "ro", "clock") if "self.coord." + name in src}
    assert used >= {"_fanout", "vmap", "threshold"}
    # every attribute of the coordinator the method reads exists on the simulator's gateway too
    from mesh.sim import validator_node as VN
    gateway_src = inspect.getsource(VN.AdmissionGatewayApp)
    for name in used - {"validator_urls"}:                       # validator_urls is read with a default
        assert ("self." + name) in gateway_src or ("def " + name) in gateway_src, name
