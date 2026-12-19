"""Isolated traffic classes. Evidence cannot HOL a heartbeat."""

from __future__ import annotations

from enum import Enum


class Plane(str, Enum):
    MEMBERSHIP = "membership"
    HEARTBEAT = "heartbeat"
    COLLECTIVE = "collective"
    EXPERT = "expert"
    CHECKPOINT = "checkpoint"
    DISCOVERY = "discovery"

    @property
    def topic(self) -> str:
        return f"mesh/{self.value}/1"


# Higher number = served first when a mux has a backlog.
PLANE_PRIORITY: dict[Plane, int] = {
    Plane.HEARTBEAT: 100,
    Plane.MEMBERSHIP: 90,
    Plane.DISCOVERY: 80,
    Plane.CHECKPOINT: 40,
    Plane.COLLECTIVE: 30,
    Plane.EXPERT: 10,
}


def compare_plane(left: Plane, right: Plane) -> int:
    return PLANE_PRIORITY[right] - PLANE_PRIORITY[left]


def syncer_subscribe_planes(region: str | None = None) -> tuple[Plane, ...]:
    """Topics a dest-split plane home should gossip-mesh.

    Subscribing every relay to every plane made relay_d flood-forward Relora
    Poll/Deliver ACKs until gossipsub ``Send Queue full``, so the ctl-adjacent
    box never landed remote evidence (ae39/ae40 ``nodes=1/4``). Override with
    ``MESH_FABRIC_SUBSCRIBE_PLANES=membership,expert,...``. Unset + no
    ``MESH_BACKBONE_PLANE_HOME`` keeps the old all-planes mesh.
    """
    import os

    raw = os.environ.get("MESH_FABRIC_SUBSCRIBE_PLANES", "").strip()
    if raw:
        names = {chunk.strip().lower() for chunk in raw.split(",") if chunk.strip()}
        chosen = tuple(plane for plane in Plane if plane.value in names)
        if chosen:
            return chosen
    if os.environ.get("MESH_BACKBONE_PLANE_HOME", "0") != "1":
        return tuple(Plane)
    name = (region or os.environ.get("MESH_BACKBONE_REGION", "")).strip().lower()
    # ctl (relay_d): membership / health / GDN2C. Not Relora.
    if name in ("relay_d", "ctl"):
        return (
            Plane.MEMBERSHIP,
            Plane.HEARTBEAT,
            Plane.DISCOVERY,
            Plane.COLLECTIVE,
        )
    # owner (relay_c): Relora evidence (expert) + state (checkpoint plane).
    if name in ("relay_c", "owner"):
        return (
            Plane.MEMBERSHIP,
            Plane.HEARTBEAT,
            Plane.DISCOVERY,
            Plane.EXPERT,
            Plane.CHECKPOINT,
        )
    # ckpt (relay_m): CSRDA + fleet checkpoint.
    if name in ("relay_m", "ckpt"):
        return (
            Plane.MEMBERSHIP,
            Plane.HEARTBEAT,
            Plane.DISCOVERY,
            Plane.COLLECTIVE,
            Plane.CHECKPOINT,
        )
    return tuple(Plane)
