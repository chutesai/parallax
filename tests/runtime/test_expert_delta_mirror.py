"""Expert version blobs from an untrusted blob mirror, verified against the seed's signed answer.

The mirror is the join lane's (mesh/participant/blob_mirror.py), a SEPARATE process over a
directory: it holds no key.  A seed given that directory writes every blob it holds there under
the blob's sha-256 content id and names that id in its signed answer.  A learner under sealed
mirror addresses (``MESH_EVL_MIRRORS_<n>``) asks a mirror first, over HTTP, a connection it opens,
and goes on to the seed when the mirror is down, has not got the blob, or answers with other bytes.
Learners here are sealed to dial out only (``learner_serves`` 0).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from nacl.signing import SigningKey

from mesh.runtime import expert_delta_seed as EDS
from mesh.wire import ids
from tests.runtime.test_expert_delta_seed import RUN_ID, WK, KitExpertLearner, SLOTS, _NoRelay, _policy, frames  # noqa: F401

REPO = Path(__file__).resolve().parents[2]


def _mirror(directory: Path):
    """A real mirror process on a free port; (process, url)."""
    directory.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "mesh.participant.blob_mirror", "--directory", str(directory),
         "--host", "127.0.0.1", "--port", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(REPO),
        env=dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1"))
    line = proc.stdout.readline()
    assert "BLOB_MIRROR_READY" in line, line
    return proc, f"http://127.0.0.1:{int(line.rsplit('port=', 1)[1])}"


def _end(proc) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def _learner(policy, seeds, shape, *, node_id: int, mirrors) -> KitExpertLearner:
    kel = KitExpertLearner(
        stub=_NoRelay(), run_id=RUN_ID, composer_id=node_id, seed=bytes(SigningKey.generate()),
        participant_id=f"p{node_id}", incarnation=1, proof_fn=lambda: b"", policy=None,
        layers=shape["layers"], experts=shape["experts"], d_in=shape["d_in"], inter=shape["inter"], rank=shape["rank"],
        slots=SLOTS,
    )
    sealed = EDS.seal_mirror_urls(mirrors)
    assert all(len(v) <= 256 for v in sealed.values())
    kel.peer = EDS.ExpertDeltaClient(policy, seeds, run_id=RUN_ID, node_id=node_id, numel=2 * shape["inter"] * shape["d_in"],
                                     mirrors=EDS.sealed_mirror_urls(sealed))
    return kel


def _seed(policy, key, shape, mirror_dir: Path | None):
    seed = EDS.ExpertDeltaSeed(policy, key, run_id=RUN_ID, numel=2 * shape["inter"] * shape["d_in"])
    addr = seed.start()
    if mirror_dir is not None:
        seed.set_mirror_dir(mirror_dir)
    return seed, addr


def test_a_learner_takes_the_versions_from_a_mirror_and_nothing_from_the_seed_but_the_signed_answer(frames, tmp_path):
    key = SigningKey.generate()
    policy = _policy([key], wire=2, learner_serves=0)
    shape = frames["shape"]
    proc, url = _mirror(tmp_path / "mirror")
    seed, addr = _seed(policy, key, shape, tmp_path / "mirror")
    kel = _learner(policy, [addr], shape, node_id=1_000_021, mirrors=[url])
    try:
        entries = [seed.add_frame(frames[name]) for name in ("full0", "d1", "d2")]
        assert all(e.get("m") and len(e["m"]) == 72 for e in entries)
        assert seed.totals["mirror_blobs_written"] == 3
        assert kel.pull([WK]) == 3
        assert kel.versions[WK] == (2, frames["checksum"][2]) and torch.equal(kel.codes[WK], frames["codes"][2])
        st = kel.peer.stats
        assert st["blobs_from_mirrors"] == 3 and st["bytes_from_mirrors"] == sum(int(e["n"]) for e in entries)
        assert st["bytes_from_seeds"] == 0 and st["bytes_from_peers"] == 0 and st["mirror_misses"] == 0
        assert seed.totals["bytes_to_seed_only_learners"] == 0 and kel.stub.calls == 0
        assert kel.peer.node._listener is None                         # still a learner that only dials out
    finally:
        kel.peer.stop()
        seed.stop()
        _end(proc)


def test_a_mirror_that_answers_with_other_bytes_is_found_out_and_the_seed_is_used(frames, tmp_path):
    key = SigningKey.generate()
    policy = _policy([key], wire=2, learner_serves=0)
    shape = frames["shape"]
    proc, url = _mirror(tmp_path / "mirror")
    seed, addr = _seed(policy, key, shape, tmp_path / "mirror")
    kel = _learner(policy, [addr], shape, node_id=1_000_022, mirrors=[url])
    try:
        entry = seed.add_frame(frames["full0"])
        d1 = seed.add_frame(frames["d1"])
        # the mirror's operator (not trusted) puts other bytes under the full copy's name: same length,
        # one bit changed; and bytes of another blob under the delta's name
        path = tmp_path / "mirror" / entry["m"]
        raw = bytearray(path.read_bytes())
        raw[len(raw) // 2] ^= 1
        path.write_bytes(bytes(raw))
        (tmp_path / "mirror" / d1["m"]).write_bytes(bytes(raw))
        assert kel.pull([WK]) == 2
        assert kel.versions[WK] == (1, frames["checksum"][1]) and torch.equal(kel.codes[WK], frames["codes"][1])
        st = kel.peer.stats
        assert st["blobs_from_mirrors"] == 0 and st["bytes_from_mirrors"] == 0
        assert st["mirror_wrong_bytes"] == 2 and st["mirror_misses"] == 2
        assert st["bytes_from_seeds"] == int(entry["n"]) + int(d1["n"]) and kel.stub.calls == 0
    finally:
        kel.peer.stop()
        seed.stop()
        _end(proc)


def test_with_the_mirror_down_or_empty_the_learner_takes_the_versions_from_the_seed(frames, tmp_path):
    key = SigningKey.generate()
    policy = _policy([key], wire=2, learner_serves=0)
    shape = frames["shape"]
    proc, url = _mirror(tmp_path / "served")                         # serves a directory the seed does NOT fill
    seed, addr = _seed(policy, key, shape, tmp_path / "filled")
    kel = _learner(policy, [addr], shape, node_id=1_000_023, mirrors=[url])
    try:
        seed.add_frame(frames["full0"])
        assert kel.pull([WK]) == 1                                    # the mirror has nothing: 404, then the seed
        assert kel.peer.stats["mirror_misses"] == 1 and kel.peer.stats["bytes_from_seeds"] > 0
        _end(proc)                                                    # now nothing listens at the sealed address
        seed.add_frame(frames["d1"])
        t0 = time.monotonic()
        assert kel.pull([WK]) == 1 and kel.versions[WK] == (1, frames["checksum"][1])
        assert time.monotonic() - t0 < 10.0
        assert kel.peer.stats["mirror_misses"] == 2 and kel.peer.stats["blobs_from_mirrors"] == 0
        assert kel.stub.calls == 0
    finally:
        kel.peer.stop()
        seed.stop()
        if proc.poll() is None:
            _end(proc)


def test_without_sealed_mirrors_no_mirror_is_asked_and_answers_name_none(frames):
    key = SigningKey.generate()
    policy = _policy([key], wire=2, learner_serves=0)
    shape = frames["shape"]
    seed, addr = _seed(policy, key, shape, None)
    try:
        entry = seed.add_frame(frames["full0"])
        assert "m" not in entry and "mirror_blobs_written" not in seed.totals
        client = EDS.ExpertDeltaClient(policy, [addr], run_id=RUN_ID, node_id=1_000_024, numel=2 * shape["inter"] * shape["d_in"])
        assert client.mirror is None and "bytes_from_mirrors" not in client.stats
        client.stop()
    finally:
        seed.stop()
    assert EDS.sealed_mirror_urls({}) == [] and EDS.sealed_mirror_urls(None) == []
    for bad in ("ftp://h:1", "h:1", "http://a b:1"):
        with pytest.raises(EDS.ExpertSwarmError):
            EDS.sealed_mirror_urls({EDS.SEALED_MIRRORS + "0": bad})
    many = [f"http://mirror-{i}.example:8{i:03d}/blobs" for i in range(20)]
    sealed = EDS.seal_mirror_urls(many)
    assert len(sealed) > 1 and all(len(v) <= 256 for v in sealed.values()) and EDS.sealed_mirror_urls(sealed) == many


def test_the_name_at_the_mirror_is_in_the_signed_answer(frames, tmp_path):
    """A learner takes the mirror name only from an answer a sealed seed key signed."""
    key = SigningKey.generate()
    policy = _policy([key], wire=2, learner_serves=0)
    shape = frames["shape"]
    seed, addr = _seed(policy, key, shape, tmp_path / "mirror")
    try:
        entry = seed.add_frame(frames["full0"])
        paths = EDS.verify_answer(seed.answer({WK: -1}), policy.cfg.seed_keys, run_id=RUN_ID)
        assert paths[WK][0]["m"] == entry["m"] == ids.cid((tmp_path / "mirror" / entry["m"]).read_bytes()).hex()
    finally:
        seed.stop()
