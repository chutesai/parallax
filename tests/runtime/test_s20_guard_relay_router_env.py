"""Regression test for relay MESH_TRUNK_ROUTER_FAMILY propagation in launch_common.py.

On the integrate lane, launch_common._cmd_relays omitted MESH_TRUNK_ROUTER_FAMILY
from relay subprocess environments, causing trunk_home._packet_identity_ok() to
evaluate router_avg.enabled() == False and silently refuse every fragment 23
router_avg offer with reason='packet_identity'.
"""
from __future__ import annotations

import inspect

from ops.launch.fine3 import launch_common as lc


def test_launch_common_relays_exports_router_family_env() -> None:
    relays_src = inspect.getsource(lc._cmd_relays)
    assert "MESH_TRUNK_ROUTER_FAMILY" in relays_src, (
        "_cmd_relays must set MESH_TRUNK_ROUTER_FAMILY on relay subprocesses so "
        "trunk_home._packet_identity_ok accepts router_avg packets"
    )
    finalize_src = inspect.getsource(lc._finalize_ceremony)
    assert "trunk_router_family" in finalize_src
