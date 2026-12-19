from __future__ import annotations

import pytest
import torch

from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.federated_relora_state import (
    FederatedExpertStateError,
    decode_federated_expert_state,
    encode_federated_expert_state,
    estimated_federated_expert_state_bytes,
    federated_expert_state_checksum,
)


def _codes(seed: int, count: int = 257) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-1, 2, (count,), generator=generator, dtype=torch.int8)


def test_patch_roundtrip_includes_scales_and_carry() -> None:
    old = _codes(1)
    new = old.clone()
    new[torch.tensor([0, 17, 63, 128, 256])] = torch.tensor(
        [1, -1, 0, 1, 0],
        dtype=torch.int8,
    )
    alphas = torch.tensor([0.25, 0.5, 0.75])
    carry = torch.randn(41, dtype=torch.bfloat16)

    encoded = encode_federated_expert_state(
        old,
        new,
        alphas,
        carry,
        kind="patch",
        base_version=4,
        new_version=5,
        scale_version=2,
        contribution_sequences=torch.tensor([7, -1, 9]),
    )
    decoded = decode_federated_expert_state(
        encoded.payload,
        old,
        expected_kind="patch",
        expected_base_version=4,
        expected_new_version=5,
        expected_state_checksum=encoded.state_checksum,
        expected_alpha_count=3,
        expected_carry_count=41,
        expected_contributor_count=3,
    )

    torch.testing.assert_close(decoded.codes, new)
    torch.testing.assert_close(decoded.alphas, alphas)
    torch.testing.assert_close(decoded.carry, carry)
    assert decoded.scale_version == 2
    torch.testing.assert_close(
        decoded.contribution_sequences,
        torch.tensor([7, -1, 9]),
    )
    assert decoded.state_checksum == federated_expert_state_checksum(
        new,
        alphas,
        carry,
        scale_version=2,
    )


def test_keyframe_does_not_depend_on_receiver_codes() -> None:
    target = _codes(2)
    unrelated = _codes(3)
    alphas = torch.tensor([0.125, 0.25])
    encoded = encode_federated_expert_state(
        torch.empty(0, dtype=torch.int8),
        target,
        alphas,
        None,
        kind="keyframe",
        base_version=-1,
        new_version=9,
        scale_version=4,
    )

    decoded = decode_federated_expert_state(
        encoded.payload,
        unrelated,
        expected_kind="keyframe",
        expected_base_version=-1,
        expected_new_version=9,
        expected_state_checksum=encoded.state_checksum,
        expected_alpha_count=2,
        expected_carry_count=0,
    )

    torch.testing.assert_close(decoded.codes, target)
    assert encoded.patch_mode == "base243"


def test_payload_and_manifest_form_one_verified_artifact() -> None:
    old = _codes(4)
    new = old.roll(1)
    alphas = torch.tensor([0.5, 0.75])
    encoded = encode_federated_expert_state(
        old,
        new,
        alphas,
        None,
        kind="patch",
        base_version=1,
        new_version=2,
        scale_version=0,
    )
    base_checksum = federated_expert_state_checksum(
        old,
        alphas,
        None,
        scale_version=0,
    )
    artifact = ExpertStateArtifact.create(
        run_id="test",
        membership_epoch=0,
        key=ExpertStateKey(2, 7),
        kind="patch",
        codec="federated-relora-state-v2",
        base_version=1,
        new_version=2,
        update_id="update-2",
        source_step=10,
        activation_step=12,
        base_checksum=base_checksum,
        new_checksum=encoded.state_checksum,
        payload=encoded.payload,
    )

    restored = ExpertStateArtifact.from_bytes(artifact.to_bytes())
    decoded = decode_federated_expert_state(
        restored.payload,
        old,
        expected_kind=restored.manifest.kind,
        expected_base_version=restored.manifest.base_version,
        expected_new_version=restored.manifest.new_version,
        expected_state_checksum=restored.manifest.new_checksum,
    )
    torch.testing.assert_close(decoded.codes, new)


def test_decode_rejects_wrong_state_checksum_and_shape_contract() -> None:
    old = _codes(5)
    new = old.clone()
    new[1] = -new[1] if int(new[1]) else 1
    encoded = encode_federated_expert_state(
        old,
        new,
        torch.tensor([0.5, 0.75]),
        None,
        kind="patch",
        base_version=0,
        new_version=1,
        scale_version=0,
    )

    with pytest.raises(FederatedExpertStateError, match="content checksum"):
        decode_federated_expert_state(
            encoded.payload,
            old,
            expected_kind="patch",
            expected_base_version=0,
            expected_new_version=1,
            expected_state_checksum="0" * 64,
        )
    with pytest.raises(FederatedExpertStateError, match="alpha count"):
        decode_federated_expert_state(
            encoded.payload,
            old,
            expected_kind="patch",
            expected_base_version=0,
            expected_new_version=1,
            expected_state_checksum=encoded.state_checksum,
            expected_alpha_count=3,
        )


def test_wire_estimator_is_bounded_by_dense_keyframe() -> None:
    tiny = estimated_federated_expert_state_bytes(
        code_numel=1_000_000,
        flip_fraction=0.001,
        alpha_count=3,
        carry_count=0,
    )
    dense = estimated_federated_expert_state_bytes(
        code_numel=1_000_000,
        flip_fraction=1.0,
        alpha_count=3,
        carry_count=0,
    )

    assert tiny < dense
    assert dense < 210_000
