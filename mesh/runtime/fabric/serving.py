"""Process-global serving identity (B3+ reply fencing).

ONE incarnation marker per Python process, shared by every producer that
answers requests: the fabric syncer registers it with the sidecar and
announces it on the heartbeat plane, every reply envelope this process
sends is stamped with it (see protocol.stamp_identity), and the backbone
server's Ping reports the same UUID. Requesters fence replies on it: a
Python relay restart behind an intact Rust sidecar changes neither the
libp2p peer id nor the sidecar boot_id — this is the ONLY signal that
survives that case.

``SERVING_START_TS`` orders incarnations of the same responder host so a
delayed old-incarnation reply is DISTINGUISHABLE from (and loses to) the
adopted newer one; UUIDs alone are unordered.
"""

from __future__ import annotations

import time
import uuid

SERVING_UUID: str = uuid.uuid4().hex
SERVING_START_TS: float = time.time()


def serving_identity() -> tuple[str, float]:
    return SERVING_UUID, SERVING_START_TS
