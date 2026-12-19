"""Failing-first tests for Check #3 (non-owner Spark/MLX attach) and Check #4 (opening/bootstrap/hydration/TrainerMounts)."""
from __future__ import annotations

import pytest
from nacl.signing import SigningKey

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.runtime import fleet_native_mlx as FNM
from mesh.runtime import fleet_native_spark as FNS
from mesh.runtime import native_initial_composition as NIC
from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus as D


def _make_validators():
    seeds = {}
    entries = []
    for i in range(3):
        seed = bytes([0xD0 + i]) * 32
        pub = bytes(SigningKey(seed).verify_key.encode())
        vid = f"val-{i:02d}"
        seeds[vid] = seed
        entries.append({"validator_id": vid, "pubkey": pub})
    return seeds, entries


def _minimal_legacy_home_run(ventries, *, enabled=True):
    return {
        "v": 2,
        "run_genesis_id": "a" * 64,
        "run_id": "5" * 32,
        "lineage_id": "b" * 64,
        "allowed_capacity_classes": ["m5max-128", "spark-gb10-128"],
        "trunk_authority": S.TRUNK_AUTHORITY_LEGACY_HOME,
        "legacy_trunk_home": {
            "v": 1,
            "run_id": "5" * 32,
            "relays": ["127.0.0.1:9100", "127.0.0.1:9101", "127.0.0.1:9102"],
            "n_fragments": 24,
            "successor_profile": "eight-bee-successor-v4",
            "router_family": True,
            "gdn2_scalar_sync": "trunk_avg",
            "expert_lane": True,
            "auth_mode": "fleet_ed25519",
            "install_mode": "safe_point_journaled",
            "run_epoch": 0,
        },
        "native_initialization": {
            "v": 1,
            "mode": "signed-owner-inventory-v1",
            "inventory_cid": ids.cid(b"inv"),
            "owners": [
                {"block": 0, "participant_id": "1" * 64, "incarnation": 1},
                {"block": 1, "participant_id": "2" * 64, "incarnation": 1},
            ],
        },
        "open_admission": {
            "v": 1,
            "enabled": enabled,
            "validators": ventries,
            "quorum_threshold": 2,
            "default_record_ttl_ms": 86_400_000,
            "max_record_ttl_ms": 7 * 86_400_000,
            "require_attestation": False,
            "attestation_allowlist_mode": "validator_signed",
        },
    }


def test_requires_opening_ceremony_false_for_open_admitted_and_true_for_founder():
    vseeds, ventries = _make_validators()
    ro = _minimal_legacy_home_run(ventries)
    joiner_pub = bytes(SigningKey(bytes([0x61]) * 32).verify_key.encode())
    joiner_pid = ids.participant_id(joiner_pub)

    # Founders require the opening ceremony
    assert NIC.requires_opening_ceremony(ro, "1" * 64, 1) is True
    assert NIC.requires_opening_ceremony(ro, "2" * 64, 1) is True

    # Admitted joiner does NOT need the opening ceremony
    now_ms = 1_750_000_000_000
    raw = OA.build_admission_record(
        run_object=ro,
        participant_id=joiner_pid,
        node_pubkey=joiner_pub,
        capacity_class="spark-gb10-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=ids.sha256(b"att-61"),
        validator_seeds={"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]},
    )
    verified = OA.verify_admission_record(raw, run_object=ro, now_ms=now_ms + 100)
    assert NIC.requires_opening_ceremony(ro, joiner_pid, 1, open_admission_record=verified) is False

    # Unadmitted stranger raises REFUSED_CAPACITY
    stranger_pid = ids.participant_id(bytes(SigningKey(bytes([0x62]) * 32).verify_key.encode()))
    with pytest.raises(DynError) as ei:
        NIC.requires_opening_ceremony(ro, stranger_pid, 1)
    assert ei.value.status == D.REFUSED_CAPACITY


def test_mlx_attach_learner_accepts_open_admitted_and_refuses_stranger_or_wrong_class(monkeypatch):
    vseeds, ventries = _make_validators()
    ro = _minimal_legacy_home_run(ventries)
    joiner_pub = bytes(SigningKey(bytes([0x63]) * 32).verify_key.encode())
    joiner_pid = ids.participant_id(joiner_pub)
    now_ms = 1_750_000_000_000
    raw = OA.build_admission_record(
        run_object=ro,
        participant_id=joiner_pid,
        node_pubkey=joiner_pub,
        capacity_class="m5max-128",
        incarnation_min=1,
        incarnation_max=200,
        admitted_at_ms=now_ms,
        expires_at_ms=now_ms + 3_600_000,
        attestation_digest=ids.sha256(b"att-63"),
        validator_seeds={"val-00": vseeds["val-00"], "val-01": vseeds["val-01"]},
    )
    admit_rec = OA.verify_admission_record(raw, run_object=ro, now_ms=now_ms + 100)

    discarded = []

    class _FakeAttached:
        _session = object()

        def _ensure_session(self):
            return self._session

        def discard(self):
            discarded.append(True)

    monkeypatch.setattr("mesh.participant.backends.mlx.attach", lambda **_kw: _FakeAttached())
    monkeypatch.setattr("mesh.runtime.fleet_native_quantizer.initialize_mlx", lambda _s: None)

    inputs = type("Inputs", (), {
        "run_object": dict(ro, timing={"T_rank": 60_000}),
        "participant_id": joiner_pid,
        "incarnation": 1,
    })()
    stream = type("Stream", (), {"documents": object()})()
    export = type("Export", (), {"recipe": {"sync": {}}})()

    # Valid open-admitted MLX learner succeeds
    attached = FNM.attach_learner(
        inputs=inputs,
        stream=stream,
        export=export,
        original=None,
        rates=None,
        bookkeeping=None,
        require_mounts=lambda: None,
        accepted_class="m5max-128",
        bootstrap=None,
        open_admission_record=admit_rec,
    )
    assert isinstance(attached, _FakeAttached)
    assert not discarded

    # Missing admission record -> refused + discard()
    with pytest.raises(DynError) as ei:
        FNM.attach_learner(
            inputs=inputs,
            stream=stream,
            export=export,
            original=None,
            rates=None,
            bookkeeping=None,
            require_mounts=lambda: None,
            accepted_class="m5max-128",
            bootstrap=None,
            open_admission_record=None,
        )
    assert ei.value.status == D.REFUSED_CAPACITY
    assert len(discarded) == 1

    # Wrong capacity class -> refused + discard()
    with pytest.raises(DynError) as ei:
        FNM.attach_learner(
            inputs=inputs,
            stream=stream,
            export=export,
            original=None,
            rates=None,
            bookkeeping=None,
            require_mounts=lambda: None,
            accepted_class="spark-gb10-128",
            bootstrap=None,
            open_admission_record=admit_rec,
        )
    assert ei.value.status == D.REFUSED_CAPACITY
    assert len(discarded) == 2
