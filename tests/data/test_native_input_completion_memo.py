"""The data authority's "is native input completion sealed" answer.

It encoded and fully validated the run object twice or more for every completed grant (measured in
an unpublished measurement: about 5 percent of a relay's sampled work). Under a sealed relay tier
policy it is computed once while the run object, the execution object and the store are the same
objects. Without the sealed policy it is recomputed per call, as before.
"""


def _authority(sealed, monkeypatch):
    from mesh.control.services import native_execution as NE
    from mesh.data import grants as G

    calls = {"encode": 0, "decode": 0}
    ro = {"v": 2, "native_input_completion": {"v": 1}, **({"relay_tier_policy": {}} if sealed else {})}

    class FakeSchema:
        @staticmethod
        def encode(run):
            calls["encode"] += 1
            return b"run-object"

        @staticmethod
        def decode(raw):
            calls["decode"] += 1
            return ro

    monkeypatch.setattr(G.S, "RUN_OBJECTS", FakeSchema)
    import mesh.control.native_input_policy as NIP

    monkeypatch.setattr(NIP, "validate", lambda run: None)
    ne = object.__new__(NE.NativeGrantExecution)
    ne.raw, ne.store = b"run-object", object()
    da = object.__new__(G.DataAuthority)
    da.ro, da.native_execution, da.store = ro, ne, ne.store
    return da, calls


def test_sealed_authority_answers_native_input_completion_once_per_run_object(monkeypatch):
    da, calls = _authority(True, monkeypatch)
    assert [da._native_input_completion() for _ in range(10)] == [True] * 10
    assert calls == {"encode": 1, "decode": 1}
    da.native_execution = None
    assert da._native_input_completion() is False, "another execution object: answered again"


def test_unsealed_authority_recomputes_every_time(monkeypatch):
    da, calls = _authority(False, monkeypatch)
    assert [da._native_input_completion() for _ in range(3)] == [True] * 3
    assert calls == {"encode": 3, "decode": 3}
