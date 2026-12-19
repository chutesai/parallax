"""A checkpoint's controller payload is data with a fixed schema: never pickle, never an import by name.

A trunk home that resumes or adopts a fragment reads the checkpoint (the row
and its payloads) from a relay. Nothing signs those bytes: whoever controls
the relay chooses the controller payload AND the cid in the row, so the cid
check in ``restore_state`` proves nothing about who wrote them. The decoder
used to unpickle a ``CTLP`` payload and, for ``CTLJ``, import whatever module
the payload named and call its ``from_dict``: code execution on a trusted
home from relay bytes.

The attacker here stands where a compromised relay stands: it takes an honest
checkpoint and replaces the controller payload and its cid. The home side is
the real ``restore_state``.
"""
from __future__ import annotations

import json
import os
import pickle
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from mesh.runtime.canonical_root import canonical_json
from mesh.runtime.trunk_client import encode_state_blob, tensor_bytes
from mesh.runtime.trunk_syncer.outer import ControllerState
from mesh.runtime.trunk_syncer.syncer import (
    DefaultControllerCodec,
    FragmentSyncState,
    ReplayError,
    SyncerError,
    restore_state,
)
from mesh.runtime.trunk_syncer.wire import Checkpoint, cid_of

NUMEL = 64


def _honest_checkpoint(ctl=None):
    """What an honest home writes: the same payload layout as TrunkSyncer's checkpoint writer."""
    st = FragmentSyncState.genesis(3, torch.full((NUMEL,), 0.25, dtype=torch.bfloat16), ctl=ctl)
    pub_b = tensor_bytes(st.pub.detach().reshape(-1))
    u_b = encode_state_blob(3, dict(st.u))
    ctl_b = DefaultControllerCodec().encode(st.ctl)
    payloads = {"pub": pub_b, "u": u_b, "controller": ctl_b}
    ckpt = Checkpoint(fragment_id=3, version=0, term=1, run_epoch=0, roster_epoch=0, ingest_seq=0,
                      pub_cid=cid_of(pub_b), u_cid=cid_of(u_b), controller_cid=cid_of(ctl_b),
                      digest=str(st.digest), env_digest="e" * 32, meta_cid="")
    return st, ckpt, payloads


def _relay_swaps_controller(ckpt, payloads, evil: bytes):
    """The attacker's only act: the relay serves another controller payload under a matching cid."""
    return replace(ckpt, controller_cid=cid_of(evil)), {**payloads, "controller": evil}


class _RunsOnLoad:
    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return (os.mkdir, (self.marker,))


def test_a_pickled_controller_payload_from_the_relay_never_runs(tmp_path: Path):
    _st, ckpt, payloads = _honest_checkpoint()
    marker = tmp_path / "pickle-ran"
    evil = b"CTLP" + pickle.dumps(_RunsOnLoad(str(marker)), protocol=4)
    ckpt2, payloads2 = _relay_swaps_controller(ckpt, payloads, evil)
    with pytest.raises((SyncerError, ReplayError)):
        restore_state(ckpt2, payloads2)
    assert not marker.exists(), "relay bytes were unpickled on the home: attacker code ran"


def test_a_controller_payload_cannot_make_the_home_import_a_module(tmp_path: Path, monkeypatch):
    marker = tmp_path / "import-ran"
    moddir = tmp_path / "mods"
    moddir.mkdir()
    (moddir / "sec_h4_planted.py").write_text(
        "import os\n"
        f"os.mkdir({str(marker)!r})\n"
        "class C:\n"
        "    @classmethod\n"
        "    def from_dict(cls, d):\n"
        "        return cls()\n"
    )
    monkeypatch.syspath_prepend(str(moddir))
    _st, ckpt, payloads = _honest_checkpoint()
    evil = b"CTLJ" + canonical_json({"cls": "sec_h4_planted:C", "state": {}})
    ckpt2, payloads2 = _relay_swaps_controller(ckpt, payloads, evil)
    try:
        with pytest.raises((SyncerError, ReplayError)):
            restore_state(ckpt2, payloads2)
        assert not marker.exists(), "the home imported a module named by relay bytes"
        assert "sec_h4_planted" not in sys.modules
    finally:
        sys.modules.pop("sec_h4_planted", None)


@pytest.mark.parametrize("cls", [
    "os:system", "subprocess:Popen", "builtins:eval", "mesh.runtime.trunk_syncer.outer:ClassController",
    "mesh.runtime.trunk_syncer.wire:Envelope", "mesh.runtime.trunk_syncer.outer:ControllerState.from_dict",
    "mesh.runtime.trunk_syncer.outer", ":", "", 7, None,
])
def test_only_the_controller_class_is_accepted_by_name(cls):
    codec = DefaultControllerCodec()
    with pytest.raises(SyncerError):
        codec.decode(b"CTLJ" + json.dumps({"cls": cls, "state": {}}).encode())


def test_the_honest_controller_round_trips_with_unchanged_bytes():
    """The bytes of an honest checkpoint (and so its cid) are what they were: same tag, same JSON."""
    codec = DefaultControllerCodec()
    ctl = ControllerState(fragment_id=3, ramp_base_version=5, w_full=7.5)
    ctl.cls_state("rda").versions = 4
    data = codec.encode(ctl)
    assert data == b"CTLJ" + canonical_json({"cls": "mesh.runtime.trunk_syncer.outer:ControllerState", "state": ctl.to_dict()})
    back = codec.decode(data)
    assert type(back) is ControllerState and back.to_dict() == ctl.to_dict()
    st, ckpt, payloads = _honest_checkpoint(ctl)
    restored = restore_state(ckpt, payloads)
    assert type(restored.ctl) is ControllerState and restored.ctl.to_dict() == ctl.to_dict()
    assert restored.digests()["controller"] == st.digests()["controller"]


def test_plain_data_controllers_round_trip_without_pickle():
    codec = DefaultControllerCodec()
    for ctl in ({"calls": 3, "ema": 0.5}, {}, {"rms_window": [], "halts": 0, "late_streak": {}}, None, [1, 2.5, "x", None, True]):
        data = codec.encode(ctl)
        assert not data.startswith(b"CTLP")
        assert codec.decode(data) == ctl
        assert codec.encode(ctl) == data
    # the one legacy payload an honest writer could have produced without the controller module: None
    assert codec.decode(b"CTLP" + pickle.dumps(None, protocol=4)) is None


def test_an_object_the_decoder_would_refuse_is_refused_at_encode():
    """Never write a checkpoint this code cannot read back: no silent fallback to pickle."""
    class Opaque:
        pass

    class Dictable:
        def to_dict(self):
            return {}

        @classmethod
        def from_dict(cls, d):
            return cls()

    codec = DefaultControllerCodec()
    for obj in (Opaque(), Dictable(), {1: "non-string key"}, {"t": torch.zeros(1)}, float("nan")):
        with pytest.raises(SyncerError):
            codec.encode(obj)
    # a deployment with its own controller class names it in code, never in the payload
    own = DefaultControllerCodec(classes=[Dictable])
    assert type(own.decode(own.encode(Dictable()))) is Dictable
    with pytest.raises(SyncerError):
        codec.decode(own.encode(Dictable()))


def test_random_controller_payloads_only_ever_raise_the_decoders_error():
    """Fuzz: arbitrary bytes behind every tag, and mutated honest payloads, give SyncerError or a
    value of an allowed type; nothing else escapes and nothing large is allocated."""
    import tracemalloc

    codec = DefaultControllerCodec()
    rng = random.Random(20261216)
    honest = codec.encode(ControllerState(fragment_id=1))
    plain = codec.encode({"a": [1, 2, {"b": None}]})
    samples = [b"", b"CTL", b"CTLJ", b"CTLP", b"CTLD", b"CTLJ{", b"CTLJ[]", b"CTLJ\xff\xfe", b"CTLD" + b"[" * 5000,
               b"CTLJ" + json.dumps({"cls": "mesh.runtime.trunk_syncer.outer:ControllerState", "state": []}).encode(),
               b"CTLJ" + json.dumps({"cls": "mesh.runtime.trunk_syncer.outer:ControllerState",
                                     "state": {"classes": {"rda": {"no_such_field": 1}}}}).encode(),
               b"CTLJ" + json.dumps({"cls": "mesh.runtime.trunk_syncer.outer:ControllerState",
                                     "state": {"fragment_id": "x"}}).encode()]
    for _ in range(600):
        tag = rng.choice([b"CTLJ", b"CTLP", b"CTLD", b"", bytes(rng.randrange(256) for _ in range(4))])
        samples.append(tag + bytes(rng.randrange(256) for _ in range(rng.randrange(0, 96))))
    for base in (honest, plain):
        for _ in range(600):
            b = bytearray(base)
            for _k in range(rng.randrange(1, 4)):
                i = rng.randrange(len(b))
                b[i] = rng.randrange(256)
            samples.append(bytes(b[: rng.randrange(1, len(b) + 1)]))
    tracemalloc.start()
    try:
        for data in samples:
            try:
                out = codec.decode(data)
            except SyncerError:
                continue
            assert out is None or isinstance(out, (ControllerState, dict, list, str, int, float, bool)), type(out)
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 8 * 1024 * 1024, f"decoding small payloads allocated {peak} bytes"
    with pytest.raises(SyncerError):
        codec.decode(b"CTLD" + b" " * (DefaultControllerCodec.MAX_BYTES + 1))
