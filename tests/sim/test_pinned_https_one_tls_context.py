"""The simulator's pinned HTTPS client makes ONE TLS client context for the process, not one per request.

``mesh.sim.validator_node.pinned_https_json`` is the call the admission gateway makes to each validator signer
(three per admission) and the call a synthetic learner makes to the gateway (one per join). It built its
context with ``ssl.create_default_context()`` every time. That loads the host's certificate authorities, which
the call never uses (it verifies the peer by its pinned certificate hash): 17.2 ms each on the proving host
(``an unpublished measurement``), held by the interpreter lock. Three per admission is 52 ms of
one core in the single gateway process, which caps it near 19 admissions a second; a ramp of 1,024 learners in
60 s asks for 17. The ramp joins of the 1,024 rung queued there (unpublished engineering notes question 1).
"""
from __future__ import annotations

import ssl

import pytest

from mesh.sim import validator_node as VN


def test_three_pinned_calls_make_one_tls_context(monkeypatch):
    made = []
    real = ssl.create_default_context

    def counting(*args, **kwargs):
        ctx = real(*args, **kwargs)
        made.append(ctx)
        return ctx

    monkeypatch.setattr(ssl, "create_default_context", counting)
    monkeypatch.setattr(VN, "_PINNED_CLIENT_CONTEXT", None, raising=False)
    for _ in range(3):
        with pytest.raises(OSError):
            # nothing listens on port 1: the call fails at connect, after it has its context
            VN.pinned_https_json("https://127.0.0.1:1/sign-admission", {"x": 1}, tls_sha256=b"\0" * 32, timeout_s=2.0)
    assert len(made) == 1, f"{len(made)} TLS client contexts for three calls"


def test_the_shared_context_still_leaves_verification_to_the_pin():
    ctx = VN._pinned_client_context()
    assert ctx is VN._pinned_client_context()
    # as before: no hostname check and no authority check by the TLS layer; the caller compares the peer
    # certificate's SHA-256 with the pin before it sends anything
    assert ctx.check_hostname is False and ctx.verify_mode == ssl.CERT_NONE


def test_the_synthetic_learners_corpus_fetch_uses_the_shared_context():
    """A block fetch of the load generator made its own default context too (four blocks a grant, 1,024 learners)."""
    import inspect

    from mesh.participant.backends.synthetic import learner as L

    src = inspect.getsource(L.SyntheticLearner._fetch_and_verify_canon_block)
    assert "create_default_context" not in src and "_pinned_client_context" in src
