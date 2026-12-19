"""The simulator cluster starts its relays with the sealed relay storage keys, as the launcher does.

Without this a proof run on the simulator cluster kept the cluster's own defaults (8 blobs, 2 absolutes
and 2 checkpoint generations per trunk fragment on every relay) whatever the run object sealed; at
launch shape that is most of a run's scratch space (an unpublished measurement).
"""
from __future__ import annotations

import inspect

from mesh.control import trunk_authority as TA
from mesh.sim import cluster as C


def test_the_cluster_applies_sealed_relay_storage_keys_after_its_own_defaults():
    src = inspect.getsource(C.SimCluster)
    at_defaults = src.index('"MESH_TRUNK_KEEP_BLOBS": str(sealed_keep_blobs)')
    assert "renv.update(_relay_storage_env(lth_relay))" in src
    assert src.index("renv.update(_relay_storage_env(lth_relay))") > at_defaults
    assert src.index("renv.update(_relay_storage_env(lth_relay))") < src.index('tp = self._spawn(f"relay-{idx}", "relay", argv, env=renv)')


def test_nothing_sealed_changes_nothing_and_sealed_values_reach_the_relay_environment():
    renv = {"MESH_TRUNK_KEEP_BLOBS": "8", "MESH_TRUNK_KEEP_ABSOLUTES": "2", "MESH_TRUNK_KEEP_CHECKPOINTS": "2"}
    before = dict(renv)
    renv.update(TA.sealed_relay_storage_env({"keep_blobs": 8}))
    assert renv == before
    renv.update(TA.sealed_relay_storage_env({"relay_keep_blobs": 2, "relay_keep_absolutes": 1, "relay_keep_checkpoints": 1}))
    assert renv == {"MESH_TRUNK_KEEP_BLOBS": "2", "MESH_TRUNK_KEEP_ABSOLUTES": "1", "MESH_TRUNK_KEEP_CHECKPOINTS": "1"}
