"""A learner need not fetch the genesis initializer when a verified restore will fill the model.

On the real launch-shape run model construction fetched about 14 GB of initializer tensors
from the relays (27-74 s per layer, 9-24 minutes) and the checkpoint restore that followed
then overwrote every one of them: 20 layers on a rejoin that already held a verified local
checkpoint, and on a cold join in front of the 68.9 GB step-0 download.

Base behaviour: placeholders only for a local checkpoint with the kit's fast-restore switch on.
New, by the learner's own choice ``construct_from_checkpoint``: placeholders whenever a restore
follows, local or fetched.
"""
from __future__ import annotations

from pathlib import Path

import pytest


def test_decision_table():
    from mesh.runtime.fleet_native_spark import construct_from_placeholders as decide
    local = Path("/vol/local_checkpoints/step_1")
    # Base behaviour, unchanged.
    assert decide(local_directory=None, fast_restore_env="0", construct_from_checkpoint=False) is False
    assert decide(local_directory=None, fast_restore_env="1", construct_from_checkpoint=False) is False
    assert decide(local_directory=local, fast_restore_env="0", construct_from_checkpoint=False) is False
    assert decide(local_directory=local, fast_restore_env="1", construct_from_checkpoint=False) is True
    for off in ("", "false", "no", "off", "0"):
        assert decide(local_directory=local, fast_restore_env=off, construct_from_checkpoint=False) is False
    # The learner's choice: a cold join (no local directory) and a rejoin both skip the fetch.
    assert decide(local_directory=None, fast_restore_env="0", construct_from_checkpoint=True) is True
    assert decide(local_directory=local, fast_restore_env="0", construct_from_checkpoint=True) is True
    # Only the literal option value selects it.
    assert decide(local_directory=None, fast_restore_env="0", construct_from_checkpoint=1) is False


def test_construct_reads_the_learner_option_not_the_environment(monkeypatch):
    import inspect
    from mesh.participant import local_options as LO
    from mesh.runtime import fleet_native_spark as M
    source = inspect.getsource(M.AcceptedSpark.construct)
    assert "construct_from_placeholders(" in source and "_local_options.get('construct_from_checkpoint')" in source
    LO.reset()
    assert LO.get("construct_from_checkpoint") is False
    monkeypatch.setenv("MESH_CONSTRUCT_FROM_CHECKPOINT", "1")
    assert LO.get("construct_from_checkpoint") is False, "an environment variable must not select the new path"
