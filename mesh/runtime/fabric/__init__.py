"""Single comms fabric for Mesh.

One network, two roles:

* **syncer** — CPU, publicly reachable, listens on TCP+yamux. Merges.
* **trainer** — GPU, dial-out only, never binds a WAN socket.

gRPC is not a second stack. Planes are isolated so evidence cannot HOL
heartbeats. Ownership (O) is a caste, not ``C_fleet``.
"""

from mesh.runtime.fabric.adapter import ServicerAdapter
from mesh.runtime.fabric.auth import DurableNonce, ReplayWindow
from mesh.runtime.fabric.bus import InProcessBus, SidecarBus
from mesh.runtime.fabric.collective import FabricCollective
from mesh.runtime.fabric.flags import fabric_wan_enabled
from mesh.runtime.fabric.digest import (
    contrib_digest,
    inclusion_of,
    pack_digests,
    unpack_digests,
)
from mesh.runtime.fabric.hub import FabricHub
from mesh.runtime.fabric.identity import NodeIdentity, Role, resolve_role
from mesh.runtime.fabric.listeners import ListenViolation, assert_trainer_has_no_listeners
from mesh.runtime.fabric.membership import (
    MembershipLog,
    MemberRecord,
    View,
    ViewPhase,
)
from mesh.runtime.fabric.ownership import OwnerCaste, OwnerLease, OwnerRole
from mesh.runtime.fabric.planes import Plane
from mesh.runtime.fabric.protocol import Envelope, Kind
from mesh.runtime.fabric.reduce import (
    CommittedResult,
    HierarchicalReducer,
    RegionPartial,
    apply_correction,
)
from mesh.runtime.fabric.sidecar import Sidecar
from mesh.runtime.fabric.transport import InProcessFabric, PeerEndpoint

__all__ = [
    "NodeIdentity",
    "Role",
    "resolve_role",
    "Plane",
    "Kind",
    "Envelope",
    "MembershipLog",
    "MemberRecord",
    "View",
    "ViewPhase",
    "OwnerCaste",
    "OwnerLease",
    "OwnerRole",
    "HierarchicalReducer",
    "RegionPartial",
    "CommittedResult",
    "apply_correction",
    "InProcessFabric",
    "PeerEndpoint",
    "FabricHub",
    "FabricCollective",
    "ServicerAdapter",
    "InProcessBus",
    "SidecarBus",
    "fabric_wan_enabled",
    "Sidecar",
    "DurableNonce",
    "ReplayWindow",
    "contrib_digest",
    "inclusion_of",
    "pack_digests",
    "unpack_digests",
    "assert_trainer_has_no_listeners",
    "ListenViolation",
]
