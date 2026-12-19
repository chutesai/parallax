"""Heartbeat mailbox fan-out is OFF by default; topics still carry the beat.

ae51/ae52: the beat was triple-published (per-node topic, global topic, AND a
mailbox row per composer). The mailbox copies -- 33.8k rows for one ae47
generation on the ctl home -- sit in the same mailbox the exact/tree round
lane must Poll, and that lane starved: norms_residual submitted=33 applied=8
failed=23, router/gdn2_scalars timing out at 300s, then csrda settlement
missed its 90-minute watchdog and killed nodes.
"""

import re
from pathlib import Path

SRC = Path("mesh/runtime/backbone/client.py").read_text()


def _fanout_block() -> str:
    i = SRC.index("MESH_STEP_HEARTBEAT_MAILBOX_FANOUT")
    return SRC[i - 400 : i + 900]


def test_mailbox_fanout_is_env_gated_and_defaults_off():
    block = _fanout_block()
    assert 'os.environ.get(\n                        "MESH_STEP_HEARTBEAT_MAILBOX_FANOUT", "0"\n                    ) == "1"' in block
    # the _deliver fan-out must be INSIDE the gate
    gate_at = block.index("MESH_STEP_HEARTBEAT_MAILBOX_FANOUT")
    deliver_at = block.index("dest=_FANOUT_ALL_SLOT")
    assert deliver_at > gate_at, "fan-out must sit under the gate"


def test_both_topic_publishes_survive():
    """The beat must still reach peers, or the skew governor free-runs blind."""
    assert "sidecar.publish(own_hb_topic, wire)" in SRC
    assert "bus.publish(_STEP_HEARTBEAT_TOPIC, wire) or posted" in SRC


def test_topic_publish_still_sets_posted():
    """`posted` must not depend on the now-disabled mailbox path."""
    i = SRC.index("bus.publish(_STEP_HEARTBEAT_TOPIC, wire) or posted")
    j = SRC.index("MESH_STEP_HEARTBEAT_MAILBOX_FANOUT")
    assert i < j, "topic publish sets posted before the gated fan-out"


def test_only_heartbeat_fanout_gated_not_state():
    """State fan-out uses the same sentinel and must remain unconditional.

    EXPERT_VERSION_LOG.md Stage A3: the kind is now a variable ("state" or
    "state_keyframe") chosen from the manifest; the fan-out call itself is
    still ungated."""
    assert re.search(
        r"dest=_FANOUT_ALL_SLOT, payload=payload, kind=(\"state\"|kind), idem=idem",
        SRC,
    ), "state fan-out must be untouched"
    assert re.search(
        r"kind = \(\s*\"state_keyframe\"\s*if .*?\s*else \"state\"\s*\)",
        SRC, re.S,
    ), "state kind must be chosen from the manifest kind"


def test_dial_map_rewrites_wire_address_only(monkeypatch):
    """v4.1 regional-entry proxies: MESH_BACKBONE_DIAL_MAP rewrites the
    dial address at channel creation; canonical strings (digest, homes)
    are untouched; unmapped endpoints dial direct."""
    from mesh.runtime.backbone import client as bb_client

    monkeypatch.setenv(
        "MESH_BACKBONE_DIAL_MAP",
        "192.0.2.4:9500=192.0.2.1:9510, 192.0.2.3:9500=192.0.2.1:9511",
    )
    bb_client._DIAL_MAP = None  # re-read env
    assert bb_client._dial_address("192.0.2.4:9500") == "192.0.2.1:9510"
    assert bb_client._dial_address("192.0.2.3:9500") == "192.0.2.1:9511"
    assert bb_client._dial_address("1.2.3.4:9500") == "1.2.3.4:9500"
    bb_client._DIAL_MAP = None
    monkeypatch.delenv("MESH_BACKBONE_DIAL_MAP")
    assert bb_client._dial_address("192.0.2.4:9500") == "192.0.2.4:9500"
    bb_client._DIAL_MAP = None
