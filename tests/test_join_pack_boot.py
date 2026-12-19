"""B4 joiner-boot contract: what the trainer's v2 pack path must enforce.

Pins the pieces the c_sweep loader composes (Review B4 review, 2026-08-29):

  1. trunk manifest vs the MODEL's own non-routed keys -- exact two-way
     equality incl. dtypes (load_state_dict would silently cast);
  2. the load's missing set == the enumerated expert universe exactly,
     proven against a real nn.Module load_state_dict(strict=False);
  3. assignment fencing is unrepresentable-off: provenance refuses an
     empty digest, and currentness fails on digest, revision, and layout
     mismatches (P0-3/P1-4);
  4. unverified-shard packs are marked and the marker round-trips (P1-7);
  5. decode_bank_entry rejects bound-vs-frame scale skew, real
     contribution sequences, and restart flags on bootstrap rows (P1-5);
  6. bank_root_of folds frame bytes: same versions+checksum, different
     payload => different roots (P1-5);
  7. pack_file_name is content-addressed (P1-8).

The full GPU-side install path (prepare/commit through the coordinator)
is exercised by the fleet join drill, not unit tests.
"""

from __future__ import annotations

import pytest
import torch

from mesh.runtime import join_pack as jp
from mesh.runtime.federated_relora_state import (
    encode_federated_expert_state,
)

MOE_LAYERS = (1,)
N_EXPERTS = 4
INTER, D_IN = 5, 4
MATRIX_NUMEL = INTER * D_IN
CARRY_WIDTH = 18
CONTRIBUTORS = 4


def _geometry() -> jp.PackGeometry:
    return jp.PackGeometry(
        moe_layers=MOE_LAYERS,
        n_experts=N_EXPERTS,
        projections=("up", "down"),
        matrix_numel=MATRIX_NUMEL,
        carry_width=CARRY_WIDTH,
        contributor_count=CONTRIBUTORS,
    )


def _provenance(**overrides) -> jp.PackProvenance:
    fields = dict(
        run_id="p8b-51e9deadbeef01",
        generation="51e9deadbeef01",
        completed_step=384,
        commit_cid="bafycommit01",
        final_cid="bafyfinal01",
        assignment_digest=jp.GENESIS_ASSIGNMENT_DIGEST,
        assignment_revision=0,
        node_span=2,
        layout_id="test-layout",
        owner_modulus=4,
        owner_roster=4,
        trunk_node=0,
        nodes=(0, 1),
        trunk_source="stepckpt_r0_0000384.pt",
        trunk_source_blake2b="ab" * 8,
        verified_shard_digest=True,
    )
    fields.update(overrides)
    return jp.PackProvenance(**fields)


def _entry(
    *, base_version: int = 3, scale_version: int = 2
) -> tuple[jp.BankEntry, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    codes = (
        torch.randint(
            0, 3, (2 * MATRIX_NUMEL,), generator=generator, dtype=torch.int8
        )
        - 1
    )
    alphas = torch.tensor([0.5, 0.25], dtype=torch.float32)
    carry = torch.linspace(-1.0, 1.0, CARRY_WIDTH).to(torch.bfloat16)
    entry = jp.encode_bank_keyframe(
        codes,
        alphas,
        carry,
        base_version=base_version,
        scale_version=scale_version,
        contributor_count=CONTRIBUTORS,
    )
    return entry, codes, alphas, carry


# ---------------------------------------------------------------------------
# 1 + 2: trunk manifest vs model, exact missing set via a real module
# ---------------------------------------------------------------------------


def _model() -> torch.nn.Module:
    root = torch.nn.Module()
    keys = [
        ("embed.weight", (6, 4), torch.bfloat16),
        ("norm.weight", (4,), torch.float32),
    ] + [
        (key, (INTER, D_IN), torch.bfloat16)
        for key in _geometry().expert_param_keys()
    ]
    for key, shape, dtype in keys:
        parts = key.split(".")
        module = root
        for part in parts[:-1]:
            child = getattr(module, part, None)
            if child is None:
                child = torch.nn.Module()
                module.add_module(part, child)
            module = child
        setattr(
            module,
            parts[-1],
            torch.nn.Parameter(torch.zeros(shape, dtype=dtype)),
        )
    return root


def test_model_trunk_manifest_matches_and_catches_dtype_drift() -> None:
    model = _model()
    manifest = jp.model_trunk_manifest(model.state_dict())
    assert set(manifest) == {"embed.weight", "norm.weight"}
    assert manifest["norm.weight"] == ((4,), "torch.float32")
    # A pack whose trunk silently downcast the fp32 buffer differs.
    drifted = dict(manifest)
    drifted["norm.weight"] = ((4,), "torch.bfloat16")
    assert drifted != manifest


def test_load_missing_set_equals_expert_universe_exactly() -> None:
    model = _model()
    trunk = {
        "embed.weight": torch.ones(6, 4, dtype=torch.bfloat16),
        "norm.weight": torch.ones(4),
    }
    missing, unexpected = model.load_state_dict(trunk, strict=False)
    assert not unexpected
    assert set(missing) == set(_geometry().expert_param_keys())
    # One absent trunk key surfaces as missing-not-expert (boot: fatal).
    partial = dict(trunk)
    del partial["norm.weight"]
    missing, _ = model.load_state_dict(partial, strict=False)
    assert set(missing) - set(_geometry().expert_param_keys()) == {
        "norm.weight"
    }


# ---------------------------------------------------------------------------
# 3 + 4: assignment fencing unrepresentable-off; unverified marker
# ---------------------------------------------------------------------------


def test_empty_assignment_digest_is_unconstructible() -> None:
    with pytest.raises(jp.JoinPackSchemaError, match="assignment digest"):
        _provenance(assignment_digest="")
    with pytest.raises(jp.JoinPackSchemaError, match="revision"):
        _provenance(assignment_revision=-1)
    with pytest.raises(jp.JoinPackSchemaError, match="layout"):
        _provenance(layout_id="")
    with pytest.raises(jp.JoinPackSchemaError, match="final CID"):
        _provenance(final_cid="")
    with pytest.raises(jp.JoinPackSchemaError, match="node_span"):
        _provenance(node_span=0)


def _latest(**overrides) -> dict[str, object]:
    record = {
        "run_id": "p8b-51e9deadbeef01",
        "completed_step": 384,
        "commit_cid": "bafycommit01",
        "final_cid": "bafyfinal01",
    }
    record.update(overrides)
    return record


def test_currentness_new_axes() -> None:
    provenance = _provenance()
    jp.validate_currentness(
        provenance, live_generation="51e9deadbeef01", latest_commit=_latest()
    )
    with pytest.raises(jp.JoinPackCurrentnessError, match="revision"):
        jp.validate_currentness(
            provenance,
            live_generation="51e9deadbeef01",
            latest_commit=_latest(assignment_revision=2),
        )
    with pytest.raises(jp.JoinPackCurrentnessError, match="layout"):
        jp.validate_currentness(
            provenance,
            live_generation="51e9deadbeef01",
            latest_commit=_latest(layout_id="other-layout"),
        )
    # A record that carries an assignment while the pack binds genesis.
    with pytest.raises(jp.JoinPackCurrentnessError, match="assignment"):
        jp.validate_currentness(
            provenance,
            live_generation="51e9deadbeef01",
            latest_commit=_latest(assignment_digest="abc123"),
        )


def test_currentness_predecessor_cut_keeps_every_other_axis() -> None:
    """Resume-roll doctrine (51f2): admitting the declared predecessor cut
    relaxes ONLY the run axis -- source, layout, assignment (digest AND
    revision) and object binding are checked exactly as for a same-
    generation pack."""
    provenance = _provenance()  # run p8b-51e9deadbeef01 @ 384
    live = "51e9deadbeef02"  # the generation that resumed from step 384
    declared = dict(resume_run_id="p8b-51e9deadbeef01", resume_step=384)
    jp.validate_currentness(
        provenance, live_generation=live, latest_commit=_latest(), **declared
    )
    with pytest.raises(jp.JoinPackCurrentnessError, match="dead timeline"):
        jp.validate_currentness(
            provenance, live_generation=live, latest_commit=_latest()
        )
    with pytest.raises(jp.JoinPackCurrentnessError, match="revision"):
        jp.validate_currentness(
            provenance,
            live_generation=live,
            latest_commit=_latest(assignment_revision=2),
            **declared,
        )
    with pytest.raises(jp.JoinPackCurrentnessError, match="layout"):
        jp.validate_currentness(
            provenance,
            live_generation=live,
            latest_commit=_latest(layout_id="other-layout"),
            **declared,
        )
    with pytest.raises(jp.JoinPackCurrentnessError, match="assignment"):
        jp.validate_currentness(
            provenance,
            live_generation=live,
            latest_commit=_latest(assignment_digest="abc123"),
            **declared,
        )
    with pytest.raises(jp.JoinPackCurrentnessError, match="source"):
        jp.validate_currentness(
            provenance,
            live_generation=live,
            latest_commit=_latest(source="tracker"),
            **declared,
        )
    # Object binding: a record naming the pack object still needs the
    # loaded pack's digest from the caller.
    with pytest.raises(jp.JoinPackCurrentnessError, match="content digest"):
        jp.validate_currentness(
            provenance,
            live_generation=live,
            latest_commit=_latest(content_digest="ff" * 16),
            **declared,
        )


def test_currentness_predecessor_exception_is_wave_only() -> None:
    """Review joingate P1: the restored predecessor cut is a WAVE; a
    tracker-sourced pack (no wave commit behind it) never qualifies for
    the cross-run exception, even opted-in and at the declared cut --
    while the SAME tracker pack still admits same-generation."""
    digest = "cd" * 32
    tracker = _provenance(
        source=jp.TRACKER_SOURCE,
        source_meta='{"cut":"test"}',
        commit_cid="trk1-" + "a" * 64,
        final_cid="trk1-" + "b" * 64,
    )
    record = _latest(
        source=jp.TRACKER_SOURCE,
        commit_cid=tracker.commit_cid,
        final_cid=tracker.final_cid,
        content_digest=digest,
    )
    # Same generation: admitted (opt-in + record binds the object).
    jp.validate_currentness(
        tracker,
        live_generation="51e9deadbeef01",
        latest_commit=record,
        accept_tracker=True,
        pack_content_digest=digest,
    )
    # Cross-run at the exact declared cut: refused as wave-only.
    with pytest.raises(jp.JoinPackCurrentnessError, match="wave packs only"):
        jp.validate_currentness(
            tracker,
            live_generation="51e9deadbeef02",
            latest_commit=record,
            accept_tracker=True,
            pack_content_digest=digest,
            resume_run_id="p8b-51e9deadbeef01",
            resume_step=384,
        )


def test_unverified_shard_marker_round_trips() -> None:
    provenance = _provenance(verified_shard_digest=False)
    parsed = jp.PackProvenance.from_payload(provenance.to_payload())
    assert parsed.verified_shard_digest is False
    assert jp.provenance_identity(parsed) != jp.provenance_identity(
        _provenance()
    )


# ---------------------------------------------------------------------------
# 5: decode tightening
# ---------------------------------------------------------------------------


def test_bound_scale_version_must_match_frame() -> None:
    entry, _codes, _alphas, _carry = _entry(base_version=3, scale_version=2)
    skewed = jp.BankEntry(
        payload=entry.payload,
        base_version=entry.base_version,
        scale_version=entry.scale_version + 1,
        state_checksum=entry.state_checksum,
    )
    with pytest.raises(jp.JoinPackIntegrityError, match="scale version"):
        jp.decode_bank_entry("moe0.expert1", skewed, _geometry())
    # The untampered entry decodes.
    jp.decode_bank_entry("moe0.expert1", entry, _geometry())


def test_real_contribution_sequences_are_rejected() -> None:
    _entry_ok, codes, alphas, carry = _entry()
    encoded = encode_federated_expert_state(
        torch.zeros_like(codes),
        codes,
        alphas,
        carry,
        kind="keyframe",
        base_version=-1,
        new_version=3,
        scale_version=2,
        contribution_sequences=torch.arange(CONTRIBUTORS, dtype=torch.int64),
    )
    smuggled = jp.BankEntry(
        payload=encoded.payload,
        base_version=3,
        scale_version=2,
        state_checksum=encoded.state_checksum,
    )
    with pytest.raises(
        jp.JoinPackIntegrityError, match="contribution sequences"
    ):
        jp.decode_bank_entry("moe0.expert1", smuggled, _geometry())


def test_restart_flag_is_rejected() -> None:
    entry, _codes, _alphas, _carry = _entry()
    flagged = bytearray(entry.payload)
    flagged[6] |= 0x1  # restart_after_apply wire flag
    tampered = jp.BankEntry(
        payload=bytes(flagged),
        base_version=entry.base_version,
        scale_version=entry.scale_version,
        state_checksum=entry.state_checksum,
    )
    with pytest.raises(jp.JoinPackIntegrityError):
        jp.decode_bank_entry("moe0.expert1", tampered, _geometry())


# ---------------------------------------------------------------------------
# 6 + 7: root folds frame bytes; content-addressed names
# ---------------------------------------------------------------------------


def test_bank_root_folds_frame_bytes() -> None:
    checksum = "ab" * 32
    row_a = jp.BankEntry(
        payload=b"frame-bytes-a",
        base_version=1,
        scale_version=1,
        state_checksum=checksum,
    )
    row_b = jp.BankEntry(
        payload=b"frame-bytes-b",
        base_version=1,
        scale_version=1,
        state_checksum=checksum,
    )
    assert jp.bank_root_of({"moe0.expert0": row_a}) != jp.bank_root_of(
        {"moe0.expert0": row_b}
    )


def test_pack_file_name_is_content_addressed() -> None:
    provenance = _provenance()
    digest_a = "a" * 64
    digest_b = "b" * 64
    name_a = jp.pack_file_name(provenance, digest_a)
    assert digest_a[:16] in name_a
    assert name_a != jp.pack_file_name(provenance, digest_b)
    with pytest.raises(jp.JoinPackSchemaError, match="content digest"):
        jp.pack_file_name(provenance, "")
