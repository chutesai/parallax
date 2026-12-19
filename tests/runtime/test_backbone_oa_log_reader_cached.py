"""Failing-first test verifying BackboneServicer caches OpenAdmissionStoreReader across Deliver/Register calls."""
from __future__ import annotations

from types import SimpleNamespace

from mesh.control import open_admission as OA
from mesh.runtime.backbone.server import BackboneServicer


def test_backbone_caches_open_admission_store_reader(monkeypatch):
    """_verify_open_admission_log_anchor must reuse ONE incremental OpenAdmissionStoreReader per (run_id, store)."""
    constructions: list[object] = []

    class _CountingReader:
        def __init__(self, store, ro, *, partition=None, hwm_path=None, head_log_head_provider=None):
            constructions.append(self)
            self.calls = 0

        def verify_log_integrity(self):
            self.calls += 1
            return None, None

    monkeypatch.setattr(OA, "OpenAdmissionStoreReader", _CountingReader)

    ro = {
        "run_id": "a" * 32,
        "open_admission": {"enabled": True, "max_nodes": 1000},
    }
    rt = SimpleNamespace(
        ro=ro,
        store=object(),
        members_partition=None,
        open_admission_hwm_path=None,
        signed_head_open_admit_log_head=None,
    )
    servicer = object.__new__(BackboneServicer)
    servicer.dyn_dispatcher = SimpleNamespace(context=SimpleNamespace(relay_runtime=rt))

    for _ in range(5):
        ok, err = servicer._verify_open_admission_log_anchor("a" * 32)
        assert ok and err == ""

    assert len(constructions) == 1, f"expected 1 cached OpenAdmissionStoreReader, got {len(constructions)}"
    assert constructions[0].calls == 5


def test_evidence_guard_rejects_revoked_learner_before_log_anchor_scan():
    """Revoked Tier-2 evidence_batch must be rejected by _evidence_guard before triggering open-admit log anchor I/O."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    log_anchor_calls = 0

    class _RevokingGuard:
        _verifier = SimpleNamespace(ro={"run_id": "a" * 32})

        def verify_signed_evidence(self, **kwargs):
            raise RuntimeError("REVOKED: learner revoked")

    servicer = object.__new__(BackboneServicer)
    servicer._run = lambda rid: object()
    servicer._record = lambda name: None
    servicer._evidence_guard = lambda: _RevokingGuard()

    def _fail_if_called(rid: str):
        nonlocal log_anchor_calls
        log_anchor_calls += 1
        return True, ""

    servicer._verify_open_admission_log_anchor = _fail_if_called

    hdr = pb.Header(
        run_id="a" * 32,
        membership_epoch=1,
        composer_id=0,
        node_id=1,
        dest_composer=0,
        idempotency_key="k1",
        kind="evidence_batch",
        total_bytes=4,
        dtype="opaque",
        signed_rpc_auth=b"signed-proof",
    )
    ack = servicer._accept_mailbox(iter([pb.Frame(header=hdr, payload=b"abcd")]), relayed=False)
    assert not ack.accepted
    assert "REVOKED" in ack.error
    assert log_anchor_calls == 0, "revoked evidence_batch must be refused before scanning open-admission log"
