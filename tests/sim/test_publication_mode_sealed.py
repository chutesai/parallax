"""The publication mode is the sealed run object's to say, never the record's (review F1.1, F1.4).

A version's record carries statistics that name how it was published (`pub.xadd*`: sparse additive with
its parameters, `pub.xgrid*`, `pub.xdirect`). Both independent checkers and a successor home's replay took
the mode FROM those statistics. A home could therefore stamp any mode on any version: publish one value
of every 4,096 and keep the rest in its remainder on a run that sealed 205 (or no additive publication at
all), and the checkers recomputed with the home's claim and agreed, and a successor adopted the state.

Each test runs a real home (the trunk syncer) and both checkers; the home's engine is given a mode the way
the home runner's appliers of the sealed keys give it.
"""
from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("checker_scene", Path(__file__).with_name("checker_scene.py"))
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)

from mesh.runtime.trunk_syncer import pub_additive as A  # noqa: E402
from mesh.runtime.trunk_syncer import syncer as S  # noqa: E402
from scripts import trunk_independent_oracle as KIT  # noqa: E402

BOTH = pytest.mark.parametrize("which", ["simulator", "kit"])
NODES = tuple(range(1001, 1007))
SEALED = {"v": 1, "per_block": 205, "value_bits": 1}


def _run(tmp_path, *, sealed, home_mode: str, rounds: int = 3):
    """`sealed`: the run's sealed `publication_additive` (None: not sealed). `home_mode`: what the home's
    engine publishes with ("" = the standard blob)."""
    sc = SC.Scene(tmp_path, NODES, owner=1001, run_id="fx-sec5-pub-mode")
    if sealed is not None:
        sc.lth["publication_additive"] = dict(sealed)
    sc.home.engine.exact_publication = home_mode
    for r in range(1, rounds + 1):
        for fid in sc.fids:
            for nid in sc.nodes:
                sc.offer(fid, nid, r)
        for fid in sc.fids:
            sc.until(fid, r)
    return sc


def _kinds(rep):
    return {d.kind for d in rep.divergences}


def _check(sc, which, **more):
    if which == "kit":
        more.setdefault("published_blobs", {(int(r.fragment_id), int(r.version)): b for r, b in sc.hub.records if b})
    return sc.check(which, **more)[0]


@BOTH
def test_the_honest_home_of_a_run_that_sealed_the_additive_publication_is_exact(tmp_path, which):
    sc = _run(tmp_path, sealed=SEALED, home_mode="add:205:1")
    assert all(float(r.stats.get("pub.xadd", 0.0)) == 1.0 for r in sc.records[0] if r.kind == "UPDATE")
    rep = _check(sc, which)
    assert rep.exact, [(d.kind, d.fragment_id, d.version, d.actual[:200]) for d in rep.divergences][:4]
    if which == "kit":
        assert rep.to_dict()["additive_blobs_checked"] == sum(1 for f in sc.fids for r in sc.records[f] if r.kind == "UPDATE")


@BOTH
def test_an_additive_version_on_a_run_that_did_not_seal_it_is_caught(tmp_path, which):
    """The reviewer's attack: one value per block of 4,096 published, the rest held back, nothing sealed."""
    sc = _run(tmp_path, sealed=None, home_mode="add:1:1")
    rep = _check(sc, which)
    assert not rep.exact and "publication_mode_not_sealed" in _kinds(rep), _kinds(rep)


@BOTH
def test_other_parameters_than_the_sealed_ones_are_caught(tmp_path, which):
    sc = _run(tmp_path, sealed=SEALED, home_mode="add:1:1")
    rep = _check(sc, which)
    assert not rep.exact and "publication_mode_not_sealed" in _kinds(rep), _kinds(rep)
    sc2 = _run(tmp_path / "form", sealed=SEALED, home_mode="add:205:2")
    assert "publication_mode_not_sealed" in _kinds(_check(sc2, which))


@BOTH
def test_a_version_without_the_sealed_mode_is_caught(tmp_path, which):
    sc = _run(tmp_path, sealed=SEALED, home_mode="")
    rep = _check(sc, which)
    assert not rep.exact and "publication_mode_not_sealed" in _kinds(rep), _kinds(rep)


@BOTH
def test_direct_rounding_on_a_run_that_did_not_seal_it_is_caught(tmp_path, which):
    sc = _run(tmp_path, sealed=None, home_mode="direct")
    assert any(float(r.stats.get("pub.xdirect", 0.0)) == 1.0 for r in sc.records[0])
    rep = _check(sc, which)
    assert not rep.exact and "publication_mode_not_sealed" in _kinds(rep), _kinds(rep)


def _replay(sc, fid: int, sealed_mode):
    """A successor home's replay of the fragment from its genesis over the records the relays hold."""
    from ops.a1 import genesis_manifest as gm

    manifest = gm.load_manifest(sc.genesis_dir)
    views = gm.class_views_of(manifest, fid)
    genesis = S.FragmentSyncState.genesis(fid, gm.load_pub(manifest, fid, verify=True), classes=gm.layout_of(manifest, fid).classes,
                                          digest=gm.manifest_digests(manifest)[fid], views=views)
    kw = {}
    if "sealed_publication" in inspect.signature(S.replay_streaming_from_state).parameters:
        kw["sealed_publication"] = sealed_mode      # before the fix a replay had nothing to compare a record with
    return S.replay_streaming_from_state(genesis, list(sc.records[fid]), sc.hub, fragment_id=fid, run_epoch=0, start_cursor=0,
                                         cfg=sc.home.cfg, bounds=sc.home.bounds, views=views, **kw)


def test_a_successor_does_not_adopt_a_mode_its_run_did_not_seal(tmp_path):
    sc = _run(tmp_path, sealed=None, home_mode="add:1:1")
    with pytest.raises(S.ReplayError, match="publication mode not sealed"):
        _replay(sc, 0, "")                              # the successor's run sealed no special mode
    with pytest.raises(S.ReplayError, match="publication mode not sealed"):
        _replay(sc, 0, "add:205:1")                     # or sealed other parameters


def test_a_successor_replays_the_sealed_mode_as_before(tmp_path):
    sc = _run(tmp_path, sealed=SEALED, home_mode="add:205:1")
    st = _replay(sc, 0, "add:205:1")
    assert st.digest == sc.states[0].digest and int(st.version) == int(sc.states[0].version)
    plain = _run(tmp_path / "plain", sealed=None, home_mode="")
    assert _replay(plain, 0, "").digest == plain.states[0].digest
    with pytest.raises(S.ReplayError, match="publication mode not sealed"):
        _replay(plain, 0, "add:205:1")                  # the run sealed the additive mode; the records are without it


# ---------------------------------------------------------------------------------------------------
# the script checker reads the additive blob's bytes itself
# ---------------------------------------------------------------------------------------------------

def test_the_script_checker_catches_an_additive_blob_that_installs_to_another_state(tmp_path):
    """The home records an honest digest and publishes, records and signs ANOTHER blob for the version
    (here: the next version's): a learner that installs what it is served holds another state. The
    checker compared a published blob's content id with the record and read exact delta blobs and
    compressed containers; an additive blob's bytes it never read."""
    import json
    from dataclasses import replace as dc_replace

    from mesh.runtime.backbone import trunk_home as th

    sc = _run(tmp_path, sealed=SEALED, home_mode="add:205:1")
    blobs = {(int(r.fragment_id), int(r.version)): b for r, b in sc.hub.records if b}
    assert A.is_additive(blobs[(0, 2)])
    blobs[(0, 2)] = blobs[(0, 3)]
    recs = list(sc.records[0])
    recs[1] = dc_replace(recs[1], blob_cid=recs[2].blob_cid)
    sc.records[0] = recs
    sc.proofs["0:2"] = json.loads(sc.signer.record_proof_metadata(th.check_record(recs[1]))[0][1])
    rep = sc.check("kit", published_blobs=blobs)[0]
    assert not rep.exact and "additive_blob_mismatch" in _kinds(rep), _kinds(rep)


@pytest.mark.parametrize("per_block,form", [(205, 1), (16, 4), (128, 2), (2048, 1)])
def test_the_script_checkers_reader_installs_what_the_home_builds(per_block, form):
    g = np.random.default_rng(per_block * 10 + form)
    numel = 3 * 4096 + 517
    old = A.bf16_rne((g.standard_normal(numel) * 0.05).astype(np.float32))
    vals = (g.standard_normal(numel) * 1e-3).astype(np.float32)
    vals[g.random(numel) < 0.3] = 0.0
    blob, new, _info = A.build(old, vals, A.PublicationAdditive(per_block=per_block, form=form))
    assert KIT._independent_additive_apply(old.astype("<u2").tobytes(), blob) == new.view(np.uint16).astype("<u2").tobytes()
    for bad in (blob[:-1], blob + b"\x00", b"MTAX" + blob[4:], blob[:40]):
        with pytest.raises(ValueError):
            KIT._independent_additive_apply(old.astype("<u2").tobytes(), bad)


# ---------------------------------------------------------------------------------------------------
# F1.4: the 4-bit scale is rounded up by the product's integer rule
# ---------------------------------------------------------------------------------------------------

def test_the_script_checkers_four_bit_scale_is_the_homes_on_subnormal_values():
    old = np.zeros(4096, dtype=np.uint16)
    vals = np.zeros(4096, dtype=np.float32)
    tiny = np.float32(2.0 ** -133)                       # one bf16 step among the subnormal values
    vals[0] = np.float32(5.0) * tiny
    vals[1] = np.float32(1.6) * tiny
    _blob, home_bits, _info = A.build(old, vals, A.PublicationAdditive(per_block=16, form=4))
    pub_f32 = (old.astype(np.uint32) << 16).view(np.float32)
    _f32, raw, _res = KIT._independent_additive_publication(pub_f32, old.astype("<u2").tobytes(), vals, (16, 4))
    assert np.array_equal(home_bits.view(np.uint16), np.frombuffer(raw, dtype="<u2"))


def test_the_script_checkers_four_bit_scale_is_the_homes_on_many_blocks():
    g = np.random.default_rng(4)
    numel = 8 * 4096
    old = A.bf16_rne((g.standard_normal(numel) * 0.05).astype(np.float32))
    for scale in (1e-3, 1e-20, 3e-39, 1e-41):
        vals = (g.standard_normal(numel) * scale).astype(np.float32)
        _blob, home_bits, _info = A.build(old, vals, A.PublicationAdditive(per_block=64, form=4))
        pub_f32 = (old.astype(np.uint32) << 16).view(np.float32)
        _f32, raw, _res = KIT._independent_additive_publication(pub_f32, old.astype("<u2").tobytes(), vals, (64, 4))
        assert np.array_equal(home_bits.view(np.uint16), np.frombuffer(raw, dtype="<u2")), scale


# ---------------------------------------------------------------------------------------------------
# the home runner gives the appliers the verified run object, whichever attribute holds it
# ---------------------------------------------------------------------------------------------------

def test_the_home_runner_applies_the_sealed_publication_keys_from_the_verified_run_object_it_holds():
    """A home that read and verified its run object for open admission holds it in `_oa_run_object`; the
    appliers were given `_verified_run_object` alone, so such a home skipped the sealed additive key
    without a word. (Read from the source: the runner cannot be built without a relay.)"""
    from ops.a1 import run_syncer_home as H

    src = inspect.getsource(H)
    for name in ("apply_sealed_zstd_library", "apply_sealed_publication_grid", "apply_sealed_publication_additive", "apply_sealed_home_flags"):
        assert f"{name}(self.syncer, self._verified_run_object)" not in src, name
        assert f"{name}(self.syncer, _pub_ro)" in src, name
    assert "_pub_ro = self._verified_run_object or self._oa_run_object" in src

    class Loop:
        exact_publication = False
        publication_direct = False

    assert H.sealed_publication_mode(None, Loop()) is None
    assert H.sealed_publication_mode({"legacy_trunk_home": {}}, Loop()) == ""
    assert H.sealed_publication_mode({"legacy_trunk_home": {"publication_additive": SEALED}}, Loop()) == "add:205:1"
    Loop.exact_publication = True
    assert H.sealed_publication_mode({"legacy_trunk_home": {}}, Loop()) == "auto"
    Loop.publication_direct = True
    assert H.sealed_publication_mode({"legacy_trunk_home": {"publication_direct_fallback": True}}, Loop()) == "direct_fb"
