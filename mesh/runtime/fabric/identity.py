"""Node principal and role. Composer ids are accounting, not principals."""

from __future__ import annotations

import hashlib
import os
import secrets
from dataclasses import dataclass
from enum import Enum


class Role(str, Enum):
    TRAINER = "trainer"
    SYNCER = "syncer"


def resolve_role(explicit: str | None = None, *, gpu_count: int | None = None) -> Role:
    if explicit:
        value = explicit.strip().lower()
        try:
            return Role(value)
        except ValueError as exc:
            raise ValueError(
                f"unknown role {explicit!r}, want one of {[r.value for r in Role]}"
            ) from exc
    env = os.environ.get("MESH_NODE_ROLE", "").strip().lower()
    if env:
        try:
            return Role(env)
        except ValueError as exc:
            raise ValueError(
                f"unknown MESH_NODE_ROLE {env!r}, want one of "
                f"{[r.value for r in Role]}"
            ) from exc
    if gpu_count is None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            gpu_count = len(
                [v for v in visible.split(",") if v.strip() not in ("", "-1")]
            )
        else:
            gpu_count = 0
    return Role.TRAINER if gpu_count > 0 else Role.SYNCER


@dataclass(frozen=True)
class NodeIdentity:
    """Ed25519-equivalent node id: blake2b of the persisted key material.

    The sidecar owns the real key (`node.key`). This object is the Python
    view used for roster/ownership accounting. ``node_id`` is the fleet
    integer; ``peer_id`` is the libp2p / cryptographic name.
    """

    node_id: int
    peer_id: str
    role: Role
    region: str
    composers: tuple[int, ...]
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.node_id < 0:
            raise ValueError("node_id must be >= 0")
        if not self.peer_id:
            raise ValueError("peer_id is required")
        if self.weight <= 0.0:
            raise ValueError("weight must be > 0")
        if self.role is Role.TRAINER and not self.composers:
            raise ValueError("trainer identity requires a composer interval")

    @property
    def listens(self) -> bool:
        return self.role is Role.SYNCER

    def fingerprint(self) -> str:
        body = (
            f"{self.node_id}|{self.peer_id}|{self.role.value}|"
            f"{self.region}|{self.composers}|{self.weight}"
        )
        return hashlib.blake2b(body.encode(), digest_size=16).hexdigest()


def new_peer_id(seed: bytes | None = None) -> str:
    raw = seed if seed is not None else secrets.token_bytes(32)
    return "12D3" + hashlib.blake2b(raw, digest_size=16).hexdigest()
