"""The native rank's single-process collective group on a state directory whose path has a space.

Seen inside the installed Mac application (an unpublished measurement):
its state is under ``~/Library/Application Support/...``; the native rank (the Spark backend's CPU path at the
document's small shape) never took its handoff (``HANDOFF_VIEW_FAILED ... reason=bound`` after 60 s, exit 37,
again and again). A sample of the idle rank showed its main thread asleep inside
``c10d::FileStore::FileStore``: the rendezvous was given ``Path.as_uri()``, which writes the space as ``%20``;
the store takes the text after ``file://`` as the file's name as it stands, the directory with ``%20`` in its
name does not exist, and the store waits for it for ever. Real processes; each must finish in seconds.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

PROBE = r"""
import sys, uuid
from datetime import timedelta
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import torch.distributed as dist
parent = Path(sys.argv[2])
path = parent / ('native-gloo-' + uuid.uuid4().hex)
if sys.argv[3] == 'as_uri':
    method = path.as_uri()                               # what the rank did
else:
    from mesh.runtime.fleet_native_cuda import rendezvous_init_method
    method = rendezvous_init_method(path)
import os
os.environ['GLOO_SOCKET_IFNAME'] = 'lo0' if sys.platform == 'darwin' else 'lo'
dist.init_process_group('gloo', init_method=method, rank=0, world_size=1, timeout=timedelta(seconds=20))
print('GROUP_READY', dist.get_world_size(), path.exists())
dist.destroy_process_group()
"""


def _run(parent: Path, how: str, timeout: float):
    return subprocess.run([sys.executable, "-c", PROBE, str(ROOT), str(parent), how], capture_output=True, text=True,
                          timeout=timeout)


def test_the_group_forms_under_a_directory_with_a_space(tmp_path):
    pytest.importorskip("torch")
    parent = tmp_path / "Application Support" / "ai.example.learner"
    parent.mkdir(parents=True)
    res = _run(parent, "fixed", 120)
    assert res.returncode == 0 and "GROUP_READY 1 True" in res.stdout, res.stdout[-300:] + res.stderr[-1200:]
    plain = tmp_path / "plain"
    plain.mkdir()
    res = _run(plain, "fixed", 120)                       # and as before where there is no space
    assert res.returncode == 0 and "GROUP_READY 1 True" in res.stdout, res.stderr[-1200:]


def test_the_percent_encoded_name_is_what_hung(tmp_path):
    """The defect itself, kept as a fact about the library: with the encoded name the process does not come back."""
    pytest.importorskip("torch")
    parent = tmp_path / "Application Support"
    parent.mkdir()
    with pytest.raises(subprocess.TimeoutExpired):
        _run(parent, "as_uri", 25)
