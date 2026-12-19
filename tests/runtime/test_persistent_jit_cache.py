"""A learner may keep its compiled device kernels across restarts.

On the real launch-shape run the first training step after every start took 136 s against
37-40 s for the next ones (forward 50.7 s vs 11, backward 77.4 s vs 23): the supervisor gives
each start a new private compile cache and discards it at exit.  With the learner-local option
``jit_cache_dir`` the same directory is handed to every start.  Default: unchanged.
"""
from __future__ import annotations

import inspect
import stat
from pathlib import Path

import pytest


def test_default_cache_is_private_per_generation(tmp_path: Path):
    from mesh.node_supervisor.ranks import private_rank_cache
    a = private_rank_cache(tmp_path, "tag", 0, 1)
    b = private_rank_cache(tmp_path, "tag", 0, 2)
    assert a != b
    with pytest.raises(FileExistsError):
        private_rank_cache(tmp_path, "tag", 0, 1)


def test_persistent_cache_is_the_same_directory_on_every_start(tmp_path: Path):
    from mesh.node_supervisor.ranks import persistent_rank_cache, rank_environment
    root = tmp_path / "jit"
    first = persistent_rank_cache(root, "tag", 0)
    (first / "kernel.bin").write_bytes(b"compiled")
    second = persistent_rank_cache(root, "tag", 0)
    assert second == first and (second / "kernel.bin").read_bytes() == b"compiled"
    assert stat.S_IMODE(first.stat().st_mode) == 0o700
    env = rank_environment({}, rank=0, rank_count=1, volume=tmp_path, cpu=False, gpu_ids=(0,),
                           jit_cache_tag="tag", extra={}, token=b"", backend="cuda", cache_dir=second)
    assert env["TRITON_CACHE_DIR"] == str(first)


def test_supervisor_selects_it_only_from_the_learner_option(tmp_path: Path):
    from mesh.node_supervisor import supervisor
    from mesh.participant import local_options as LO
    source = inspect.getsource(supervisor)
    assert "_local_options.load(config.volume).get('jit_cache_dir')" in source
    assert LO.load(tmp_path).get("jit_cache_dir") is None
    LO.write(tmp_path, {"jit_cache_dir": str(tmp_path / "jit")})
    assert LO.load(tmp_path)["jit_cache_dir"] == str(tmp_path / "jit")
    with pytest.raises(ValueError):
        LO.validate({"jit_cache_dir": "relative/path"})
