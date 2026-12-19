"""WAN transport selection.

``MESH_FABRIC=1`` selects the libp2p fabric stub. ``MESH_BACKBONE_GRPC=1``
is a hard escape hatch that forces the old gRPC path EVEN IF fabric is
also requested. Prod C=32 dest-split lives on fabric; putting the hatch
in the args-file env_tail (ae32-ae35) silently undid MESH_FABRIC=1 and
sent every collective to leftover ``run_backbone`` on :9500.
"""

from __future__ import annotations

import os


def fabric_wan_enabled() -> bool:
    if os.environ.get("MESH_BACKBONE_GRPC", "0") == "1":
        return False
    return os.environ.get("MESH_FABRIC", "0") == "1"
