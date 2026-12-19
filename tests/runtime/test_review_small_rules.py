"""Third review, after the fixes: four rules of single functions that an independent reading of the
pilot's code path found wrong in the first versions of this round's fixes.

1. The Barrier statement's binding joined name and value with a zero byte, so two different
   (name, value) pairs shared one binding.
2. One call that asks twice whether its caller is a relay got the first answer also for another
   message of that call.
3. A lease call with a header that is no number was refused also where the term authority is not
   sealed (the header is to be ignored there).
4. The join client honoured a wait of 0 named by the service: no pause between its calls.

Each case calls the function itself (a rule of one function); case 3 also reads the handler's text,
because a lease call needs a trunk home and that world is the term authority tests' own.
"""
from __future__ import annotations

from types import SimpleNamespace


def test_the_barrier_binding_tells_name_and_value_apart():
    from mesh.runtime.backbone import mailbox_auth as MA

    assert MA.barrier_binding("a", b"\x00b") != MA.barrier_binding("a\x00", b"b")
    assert MA.barrier_binding("a", b"b") == MA.barrier_binding("a", b"b")
    assert MA.barrier_binding("a", b"b") != MA.barrier_binding("a", b"c")


def test_the_relay_statement_answer_is_remembered_for_one_message_of_one_call(monkeypatch):
    from mesh.runtime.backbone import relay_caller_auth as RCA
    from mesh.runtime.backbone.server import BackboneServicer

    seen = []

    class _Verifier:
        def verify(self, statement, *, method, digest):
            seen.append(bytes(digest))
            if len(seen) > 1 and seen[-1] == seen[0]:
                raise RCA.RelayCallerAuthError("replayed")      # single use, as the real one
            return SimpleNamespace(relay_id="r1")

    svc = BackboneServicer.__new__(BackboneServicer)
    rt = object()
    svc._relay_caller_runtime = lambda: rt
    svc._relay_caller_verifier_cache = (rt, _Verifier())
    svc._record = lambda *_a, **_k: None
    monkeypatch.setattr(RCA, "metadata_value", lambda _ctx, _key: b"statement")
    monkeypatch.setattr(RCA, "request_digest", lambda message: bytes(message))
    ctx = object()
    first, other = b"first frame", b"another message"
    assert svc._verify_relay_caller(ctx, "TrunkSubmitEnvelope", first)[1] is not None
    assert svc._verify_relay_caller(ctx, "TrunkSubmitEnvelope", first)[1] is not None     # the same question
    assert len(seen) == 1
    svc._verify_relay_caller(ctx, "TrunkSubmitEnvelope", other)
    assert len(seen) == 2 and seen[1] == other, "another message of the call was answered from memory, unchecked"


def test_a_lease_term_header_is_not_read_where_the_term_authority_is_not_sealed():
    import inspect

    from mesh.runtime.backbone.trunk_auth import RelayTrunkAuthVerifier

    # without the key the check answers None whatever the term: the relay then reads nothing
    auth = RelayTrunkAuthVerifier.__new__(RelayTrunkAuthVerifier)
    auth._term_grant_book = lambda: None
    assert auth.lease_term_granted(1, [0], 0) is None
    import mesh.runtime.backbone.server as server_module

    src = inspect.getsource(server_module).split("    def TrunkLease(self, request, context):", 1)[1]
    assert "else False" not in src.split("_term_check(int(request.holder_id)", 1)[1].split("if _ok is False", 1)[0], (
        "a header that is no number is refused before the check is asked whether the key is sealed")


def test_the_join_client_pauses_also_when_the_service_names_no_wait():
    from mesh.control.open_admission_cli import call_with_admission_retry

    waits = []
    now = [0.0]

    def sleep(s):
        waits.append(s)
        now[0] += s

    answers = iter([(429, {}, 0.0), (429, {}, 0.0), (200, {"ok": True}, None)])
    code, _body, calls = call_with_admission_retry(lambda: next(answers), sleep=sleep, clock=lambda: now[0])
    assert code == 200 and calls == 3
    assert waits and min(waits) >= 0.05, f"called again with no pause: {waits}"
    # also for a caller that asks for no first wait
    waits.clear()
    answers = iter([(429, {}, 0.0), (200, {"ok": True}, None)])
    call_with_admission_retry(lambda: next(answers), sleep=sleep, clock=lambda: now[0], first_wait_s=0.0)
    assert waits and min(waits) >= 0.05, f"called again with no pause: {waits}"
