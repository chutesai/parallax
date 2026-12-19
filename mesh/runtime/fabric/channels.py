"""Route fabric blob pushes onto isolated sidecar block lanes.

Three families, with the expert family split per owner shard:

  ctl     GDN2C factors, tree exact, membership/heartbeats
  ckpt    fleet checkpoint blobs + CSRDA (HQ4 latent / SWA / MSA / emb)
  owner i Relora evidence + authoritative state for composer i

The sidecar speaks ``/px/block-ctl/1.0.0``, ``/px/block-ckpt/1.0.0``,
and ``/px/block-owner/{i}/1.0.0``. Extra owner protocols are idle until
named; they do not add WAN connections or processes.

``MESH_FABRIC_CHANNEL_PEERS=ctl=<peer>,owner=<peer>,ckpt=<peer>`` pins
each family to one syncer home. That is load-share, not a second gather:
the same GDN2C/CSRDA round must never be homed on two relays (aa08).
"""

from __future__ import annotations

import os

CTL = "ctl"
CKPT = "ckpt"
OWNER = "owner"
LEGACY = "block"

# Mirrors mesh.runtime.backbone.client._FANOUT_ALL_SLOT.
_FANOUT_ALL_SLOT = 1_000_000 - 1

_EVIDENCE_KINDS = frozenset(
    {"evidence", "evidence_batch", "relora", "state", "state_batch", "keyframe"}
)
_RAP_KINDS = frozenset({"rap_contrib", "rap_consensus", "rap_window"})
_CKPT_KINDS = frozenset(
    {"checkpoint", "ckpt", "fleet_ckpt", "commit", "blob"}
)


def owner_channel_count() -> int:
    raw = os.environ.get("MESH_PX_OWNER_CHANNELS", "32")
    try:
        n = int(raw)
    except (TypeError, ValueError):
        n = 32
    return max(1, n)


def owner_index(composer_id: int) -> int:
    return int(composer_id) % owner_channel_count()


def channel_peers() -> dict[str, str]:
    """Parse ``MESH_FABRIC_CHANNEL_PEERS`` (``ctl=id,owner=id,ckpt=id``)."""
    raw = os.environ.get("MESH_FABRIC_CHANNEL_PEERS", "").strip()
    out: dict[str, str] = {}
    if not raw:
        return out
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if "=" not in chunk:
            continue
        name, peer = chunk.split("=", 1)
        name = name.strip().lower()
        peer = peer.strip()
        if name and peer:
            out[name] = peer
    return out


def peer_for_channel(channel: str | None) -> str:
    if not channel:
        return ""
    return channel_peers().get(str(channel).strip().lower(), "")


# Pub/sub topics and coordination consumers occupy 900_000+ (see
# server._TOPIC_SLOT_BASE / _COORDINATION_CID_BASE). Expert composers
# are 0..world-1. Poll MUST use the same home the matching Deliver
# used: aa29 Poll hardcoded owner, so step-heartbeat + fleet-checkpoint
# prepares wrote Relay_d (ctl) and were read from Relay_m (empty).
_POLL_CTL_SLOT_FLOOR = 900_000
# RAP consensus topics (rap_server._RAP_TOPIC_SLOT_BASE). Dest-split
# RAP is homed on the OWNER relay; these must not share the pubsub
# band that poll_channel sends to CTL.
_POLL_RAP_SLOT_FLOOR = 2_000_000


def poll_channel(composer_id: int) -> str:
    """Mailbox Poll dest: owner for Relora + RAP, ctl for pubsub topics."""
    cid = int(composer_id)
    if cid >= _POLL_RAP_SLOT_FLOOR:
        return OWNER
    if cid >= _POLL_CTL_SLOT_FLOOR:
        return CTL
    return OWNER


def _is_csrda(*, kind: str, merge: str, round_key: str) -> bool:
    if merge == "csrda":
        return True
    if kind.startswith("csrda"):
        return True
    return round_key.startswith("csrda")


def route_block_push(
    *,
    kind: str = "",
    dest_composer: int | None = None,
    composer_id: int | None = None,
    merge: str = "",
    round_key: str = "",
) -> tuple[str, int | None]:
    """Return ``(ch, owner)`` for POST /push.

    State fan-out uses dest=_FANOUT_ALL_SLOT; the publishing composer
    is the owner, not the sentinel destination. CSRDA rides the ckpt
    home so HQ4 gather does not share Relay_d with GDN2C + Relora.
    """
    k = (kind or "").strip().lower()
    m = (merge or "").strip().lower()
    rk = (round_key or "").strip().lower()
    if k in _CKPT_KINDS or _is_csrda(kind=k, merge=m, round_key=rk):
        return CKPT, None
    if k in _EVIDENCE_KINDS or k in _RAP_KINDS:
        dest = -1 if dest_composer is None else int(dest_composer)
        src = 0 if composer_id is None else int(composer_id)
        if dest < 0 or dest >= _FANOUT_ALL_SLOT:
            owner = src
        else:
            owner = dest
        return OWNER, owner_index(owner)
    return CTL, None
