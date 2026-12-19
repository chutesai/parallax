"""Fleet-sliced validation of a fixed-layout val set (NEXT.md section 7,
docs/ops/VAL_MIX.md; mesh/runtime/eval_windows.py): slice partition, per-box
determinism, sidecar member breakdown, the fleet aggregate helper, spec
parsing, cadence, and unchanged defaults."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from mesh.data.loader import TokenDataset
from mesh.data.packed_docs import EOS_TOKEN_ID, PackedDocsConfig
from mesh.runtime.eval_windows import (
    IGNORE_INDEX,
    LongValCadence,
    LongValSet,
    LongValSpec,
    WindowBatch,
    fleet_slice_aggregate,
    live_rank_slice_index,
    load_val_mix_sidecar,
    parse_long_val_specs,
    parse_slice_env,
    parse_val_mix_sidecar,
    plan_window_batches,
    resolve_slice_index,
    scored_windows,
    slice_index_from_env,
    slice_windows,
    summarize_window_losses,
    sustained_uptick,
    validate_slice_cadence,
)

MEMBERS = ("web", "code", "math", "knowledge", "science", "books")


def _synthetic_sources(n: int, seed: int = 7) -> list[str]:
    rng = np.random.default_rng(seed)
    return [MEMBERS[int(i)] for i in rng.integers(0, len(MEMBERS), size=n)]


# ---------------------------------------------------------------------------
# 1. partition + determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 3, 7, 28, 100])
def test_slice_partition_covers_every_window_exactly_once(k):
    n = 2048
    seen: list[int] = []
    for box in range(k):
        seen.extend(slice_windows(n, k, box))
    assert sorted(seen) == list(range(n))          # every window once, none twice
    # a joiner with node id >= K lands on the residue class of id % K
    assert slice_windows(n, k, k + 3) == slice_windows(n, k, (k + 3) % k)
    assert slice_windows(n, 0, 5) == list(range(n))  # K = 0: the whole set


def test_slice_plans_are_deterministic_per_box_and_disjoint_across_boxes():
    n, k, bs = 300, 4, 8
    sources = _synthetic_sources(n)
    plans = {}
    for box in range(k):
        a = plan_window_batches(scored_windows(n, "slice", slice_k=k, slice_index=box),
                                batch_size=bs, sources=sources, slice_k=k, slice_index=box)
        b = plan_window_batches(scored_windows(n, "slice", slice_k=k, slice_index=box),
                                batch_size=bs, sources=sources, slice_k=k, slice_index=box)
        assert a == b                                    # same box, same batches
        plans[box] = a
    covered = sorted(w for p in plans.values() for wb in p for w in wb.windows)
    assert covered == list(range(n))
    for p in plans.values():
        for wb in p:
            assert wb.in_slice and len(set(wb.windows)) == len(wb.windows)
            assert all(sources[w] == wb.source for w in wb.windows)   # member-pure
            assert len(wb.rows) == bs                               # constant shape
            assert wb.rows[:wb.n_real] == wb.windows and wb.pad == bs - wb.n_real
    # box i + K takes box i's slice
    assert plans[1] == plan_window_batches(scored_windows(n, "slice", slice_k=k, slice_index=k + 1),
                                           batch_size=bs, sources=sources, slice_k=k, slice_index=k + 1)
    with pytest.raises(ValueError):
        scored_windows(n, "slice", slice_k=0)
    with pytest.raises(ValueError):
        scored_windows(n, "bogus")


# ---------------------------------------------------------------------------
# 2. sidecar breakdown math
# ---------------------------------------------------------------------------

def _window_loss(w: int, sources) -> float:
    # a synthetic per-window NLL: member offset + a window-specific term
    return 1.0 + MEMBERS.index(sources[w]) * 0.5 + (w % 13) * 0.01


def _batch_losses(batches, sources):
    # unpacked windows all carry seq_len targets, so a batch's token mean is
    # the mean of its real windows' means (pad rows are masked out)
    return [float(np.mean([_window_loss(w, sources) for w in wb.windows])) for wb in batches]


def test_sidecar_breakdown_matches_true_member_means_full_and_slice():
    n, k, bs = 256, 5, 8
    sources = _synthetic_sources(n)
    truth = {m: np.mean([_window_loss(w, sources) for w in range(n) if sources[w] == m]) for m in MEMBERS}
    # full mode with slice K: NAME_real, per member, plus this box's slice rows
    box = 2
    full = plan_window_batches(list(range(n)), batch_size=bs, sources=sources, slice_k=k, slice_index=box)
    rows = summarize_window_losses("val_mix", full, _batch_losses(full, sources), mode="full",
                                   slice_k=k, slice_index=box)
    assert rows["val_mix_real"] == pytest.approx(np.mean([_window_loss(w, sources) for w in range(n)]))
    for m in MEMBERS:
        assert rows[f"val_mix_real_by_source/{m}"] == pytest.approx(truth[m])
    mine = slice_windows(n, k, box)
    assert rows["val_mix_slice_windows"] == len(mine) and rows["val_mix_slice_index"] == box
    assert rows["val_mix_slice_real"] == pytest.approx(np.mean([_window_loss(w, sources) for w in mine]))
    for m in MEMBERS:
        ws = [w for w in mine if sources[w] == m]
        if ws:
            assert rows[f"val_mix_slice_real_by_source/{m}"] == pytest.approx(np.mean([_window_loss(w, sources) for w in ws]))
    # slice mode alone: the same slice rows from the slice-only plan
    sl = plan_window_batches(mine, batch_size=bs, sources=sources, slice_k=k, slice_index=box)
    srows = summarize_window_losses("val_mix", sl, _batch_losses(sl, sources), mode="slice",
                                    slice_k=k, slice_index=box)
    assert "val_mix_real" not in srows
    assert srows["val_mix_slice_real"] == pytest.approx(rows["val_mix_slice_real"])
    assert srows["val_mix_slice_windows"] == rows["val_mix_slice_windows"]
    for key in [key for key in rows if key.startswith("val_mix_slice_")]:
        assert srows[key] == pytest.approx(rows[key])
    # the fleet's K slice rows reassemble the full mean exactly
    fleet = []
    for b in range(k):
        ws = slice_windows(n, k, b)
        p = plan_window_batches(ws, batch_size=bs, sources=sources, slice_k=k, slice_index=b)
        r = summarize_window_losses("val_mix", p, _batch_losses(p, sources), mode="slice", slice_k=k, slice_index=b)
        fleet.append({"index": r["val_mix_slice_index"], "windows": r["val_mix_slice_windows"], "mean": r["val_mix_slice_real"]})
    agg = fleet_slice_aggregate(fleet, n_windows=n, slice_k=k)
    assert agg["coverage"] == 1.0 and agg["windows"] == n and agg["slices"] == k
    assert agg["mean"] == pytest.approx(rows["val_mix_real"])
    with pytest.raises(ValueError):
        summarize_window_losses("v", full, [0.0], mode="full")


def test_parse_val_mix_sidecar_validates():
    meta = {"schema": "val_mix:1", "n_windows": 3, "windows": [{"source": "web", "start": 1},
                                                               {"source": "code", "start": 2},
                                                               {"source": "web", "start": 3}]}
    assert parse_val_mix_sidecar(meta) == ("web", "code", "web")
    assert parse_val_mix_sidecar(meta, n_windows=2) == ("web", "code", "web")
    with pytest.raises(ValueError):
        parse_val_mix_sidecar(meta, n_windows=4)
    with pytest.raises(ValueError):
        parse_val_mix_sidecar({"schema": "other:1", "windows": []})
    with pytest.raises(ValueError):
        parse_val_mix_sidecar({"schema": "val_mix:1", "n_windows": 2, "windows": [{"source": "web"}]})
    with pytest.raises(ValueError):
        parse_val_mix_sidecar({"schema": "val_mix:1", "windows": [{"start": 0}]})


def _write_val(tmp_path, *, seq_len: int, windows: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(windows):
        row = rng.integers(1, 100, size=seq_len + 1).astype(np.uint32)
        row[5] = EOS_TOKEN_ID
        row[seq_len - 4] = EOS_TOKEN_ID
        row[seq_len - 3:seq_len] = EOS_TOKEN_ID
        rows.append(row)
    path = tmp_path / "val_mix_t.u32.bin"
    np.concatenate(rows).tofile(path)
    return path, rows


def test_long_val_set_loads_sidecar_plans_and_masks_pad_rows(tmp_path, monkeypatch):
    seq_len, n, bs, k = 16, 12, 4, 3
    path, rows = _write_val(tmp_path, seq_len=seq_len, windows=n)
    sources = ["web", "web", "code", "web", "code", "code", "web", "math", "web", "code", "math", "web"]
    (tmp_path / "val_mix_t.u32.bin.json").write_text(json.dumps(
        {"schema": "val_mix:1", "n_windows": n, "windows": [{"source": s, "start": i} for i, s in enumerate(sources)]}))
    assert load_val_mix_sidecar(str(path), n_windows=n) == tuple(sources)
    assert load_val_mix_sidecar(str(tmp_path / "nope.u32.bin")) is None
    monkeypatch.setenv("MESH_PX_OUTER_NODE_ID", "4")      # node 4 of K=3 -> residue 1
    spec = LongValSpec(name="val_mix", seq_len=seq_len, source=str(path), batches=0, packed=False, slice_k=k)
    (vs,) = LongValSet.build([spec], local_cls=TokenDataset, stream_cls=lambda urls, seq_len: None,
                             batch_size=bs, default_batches=1)
    assert vs.batches == 3 and vs.sources == tuple(sources) and vs.slice_index == 4 and vs.slice_k == k
    sl = vs.plan("slice", batch_size=bs)
    assert sorted(w for wb in sl for w in wb.windows) == [1, 4, 7, 10]
    assert [wb.source for wb in sl] == ["web", "code", "math"] and all(wb.pad > 0 for wb in sl)
    assert vs.plan("slice", batch_size=bs) is sl                      # cached, deterministic
    # pad rows: masked targets, ignore index returned, inputs are real windows repeated
    wb = sl[0]
    ids, targets, cu, max_len, ign = vs.window_batch(wb, packed_config=None)
    assert ids.shape == (bs, seq_len) and cu is None and ign == IGNORE_INDEX
    assert (targets[wb.n_real:] == IGNORE_INDEX).all() and (targets[:wb.n_real] != IGNORE_INDEX).all()
    assert ids[0].tolist() == rows[wb.windows[0]][:-1].astype(np.int64).tolist()
    assert torch.equal(ids[wb.n_real], ids[0])                        # repeat of the first real row
    # packed: cu_seqlens present, pad rows fully masked with the config's ignore index
    vp = LongValSet(spec=spec, dataset=vs.dataset, batches=vs.batches, sources=vs.sources, slice_index=1)
    vp.spec = LongValSpec(name="val_mix", seq_len=seq_len, source=str(path), batches=3, packed=True, slice_k=k)
    cfg = PackedDocsConfig(enabled=True)
    _, ptargets, pcu, _, pign = vp.window_batch(wb, packed_config=cfg)
    assert pcu is not None and pign == cfg.ignore_index and (ptargets[wb.n_real:] == cfg.ignore_index).all()
    # a full plan with a sidecar is member- and slice-pure and covers every scored window once
    full = vs.plan("full", batch_size=bs)
    assert sorted(w for wb in full for w in wb.windows) == list(range(n))
    assert all(len({sources[w] for w in wb.windows}) == 1 for wb in full)
    assert all(len({w % k == 1 for w in wb.windows}) == 1 for wb in full)
    # an unpadded full-set batch keeps the historical unmasked call
    plain = LongValSpec(name="val_plain", seq_len=seq_len, source=str(path), batches=0, packed=False)
    (vplain,) = LongValSet.build([plain], local_cls=TokenDataset, stream_cls=None, batch_size=bs,
                                 default_batches=1, slice_index=0, sidecars=False)
    assert vplain.sources is None
    fp = vplain.plan("full", batch_size=bs)
    assert [wb.windows for wb in fp] == [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)] and all(wb.pad == 0 for wb in fp)
    ids0, t0, cu0, _, ign0 = vplain.window_batch(fp[1], packed_config=None)
    ref_ids, ref_t, _, _ = vplain.batch(1, batch_size=bs, packed_config=None)
    assert ign0 is None and torch.equal(ids0, ref_ids) and torch.equal(t0, ref_t)


# ---------------------------------------------------------------------------
# 3. fleet aggregate helper
# ---------------------------------------------------------------------------

def test_fleet_slice_aggregate_weights_dedups_and_reports_coverage():
    rows = [{"index": 0, "windows": 512, "mean": 2.0}, {"index": 1, "windows": 512, "mean": 3.0},
            {"index": 2, "windows": 512, "mean": 2.5}, {"index": 3, "windows": 512, "mean": 2.5}]
    agg = fleet_slice_aggregate(rows, n_windows=2048, slice_k=4)
    assert agg == {"mean": 2.5, "windows": 2048, "coverage": 1.0, "incomplete": False, "boxes": 4, "slices": 4, "duplicates": 0}
    # one slice missing: coverage drops, the aggregate is marked incomplete, the mean is over the scored windows
    part = fleet_slice_aggregate(rows[:3], n_windows=2048, slice_k=4)
    assert part["coverage"] == 0.75 and part["windows"] == 1536 and part["mean"] == pytest.approx(2.5) and part["incomplete"] is True
    # a joiner (node 5 -> residue 1) duplicates slice 1: averaged, counted once
    dup = fleet_slice_aggregate(rows + [{"index": 5, "windows": 512, "mean": 5.0}], n_windows=2048, slice_k=4)
    assert dup["duplicates"] == 1 and dup["boxes"] == 5 and dup["windows"] == 2048
    assert dup["mean"] == pytest.approx((2.0 + 4.0 + 2.5 + 2.5) / 4)
    # unequal slices weight by windows; junk rows are ignored
    une = fleet_slice_aggregate([{"index": 0, "windows": 3, "mean": 1.0}, {"index": 1, "windows": 1, "mean": 5.0},
                                 {"index": 2, "windows": 0, "mean": 9.0}, {"index": "x", "windows": 1, "mean": 1.0},
                                 {"index": 3, "windows": 4, "mean": float("nan")}], n_windows=4)
    assert une["mean"] == pytest.approx(2.0) and une["boxes"] == 2 and une["coverage"] == 1.0
    empty = fleet_slice_aggregate([], n_windows=2048)
    assert math.isnan(empty["mean"]) and empty["coverage"] == 0.0 and empty["windows"] == 0 and empty["incomplete"] is True


def _slice_row(n, k, box_index, loss_of=lambda w: 2.0 + (w % 5) * 0.1):
    ws = slice_windows(n, k, box_index)
    return {"index": box_index % k, "windows": len(ws), "mean": float(np.mean([loss_of(w) for w in ws]))}


def test_live_rank_covers_departed_box_and_joiner_fills_the_hole():
    n, k = 2048, 4
    fleet = [0, 1, 2, 3]                      # node ids == ranks at launch
    ranks = {b: live_rank_slice_index(b, fleet) for b in fleet}
    assert ranks == {0: 0, 1: 1, 2: 2, 3: 3}
    full = fleet_slice_aggregate([_slice_row(n, k, ranks[b]) for b in fleet], n_windows=n, slice_k=k)
    assert full["coverage"] == 1.0 and not full["incomplete"]
    # box 2 dies: survivors shift down (box 3 re-covers residue 2), residue 3 is uncovered -> incomplete
    live = [0, 1, 3]
    ranks = {b: live_rank_slice_index(b, live) for b in live}
    assert ranks == {0: 0, 1: 1, 3: 2}
    dead = fleet_slice_aggregate([_slice_row(n, k, ranks[b]) for b in live], n_windows=n, slice_k=k)
    assert dead["coverage"] == 0.75 and dead["incomplete"] is True and dead["slices"] == 3 and dead["duplicates"] == 0
    # a joiner with node id 7 (>= K) takes the vacated rank 3: every residue covered again, no duplicate
    live = [0, 1, 3, 7]
    ranks = {b: live_rank_slice_index(b, live) for b in live}
    assert ranks[7] == 3 and sorted(ranks.values()) == [0, 1, 2, 3]
    back = fleet_slice_aggregate([_slice_row(n, k, ranks[b]) for b in live], n_windows=n, slice_k=k)
    assert back["coverage"] == 1.0 and not back["incomplete"] and back["duplicates"] == 0
    assert back["mean"] == pytest.approx(full["mean"])
    # under the node-id fallback the same joiner duplicates slice 3 and residue 2 stays uncovered forever
    old = fleet_slice_aggregate([_slice_row(n, k, b % k) for b in live], n_windows=n, slice_k=k)
    assert old["coverage"] == 0.75 and old["incomplete"] and old["duplicates"] == 1
    # more live boxes than K: ranks >= K duplicate (rank % K), still complete
    live = [0, 1, 2, 3, 9]
    many = fleet_slice_aggregate([_slice_row(n, k, live_rank_slice_index(b, live)) for b in live], n_windows=n, slice_k=k)
    assert many["coverage"] == 1.0 and many["duplicates"] == 1 and many["boxes"] == 5
    # the peer list need not contain self; ids are folded to a set
    assert live_rank_slice_index(5, [0, 9, 9, 5]) == 1


def test_resolve_slice_index_sources():
    env = {"MESH_PX_OUTER_NODE_ID": "7"}
    assert resolve_slice_index(env, live_node_ids=[0, 1, 3]) == (3, "live_rank")       # rank among live boxes
    assert resolve_slice_index(env, live_node_ids=[]) == (7, "node_id")                # an empty view is not trusted
    assert resolve_slice_index(env, live_node_ids=None) == (7, "node_id")              # no live view at all
    assert resolve_slice_index({**env, "MESH_EVAL_VAL_SLICE_INDEX": "2"}, live_node_ids=[0, 1, 3]) == (2, "override")
    assert resolve_slice_index({}, live_node_ids=None) == (0, "default")
    assert resolve_slice_index({}, live_node_ids=None, default=4) == (4, "default")
    assert resolve_slice_index({}, live_node_ids=[1, 2]) == (0, "live_rank")           # default id 0 ranks first
    with pytest.raises(ValueError):
        resolve_slice_index({"MESH_PX_OUTER_NODE_ID": "n7"}, live_node_ids=[0])


def test_set_slice_index_drops_cached_plans():
    spec = LongValSpec(name="val_mix", seq_len=8, source="/x", batches=3, slice_k=4)
    vs = LongValSet(spec=spec, dataset=None, batches=3, sources=None, slice_index=0)
    p0 = vs.plan("slice", batch_size=4)
    assert sorted(w for wb in p0 for w in wb.windows) == [0, 4, 8]
    assert vs.set_slice_index(0) is False and vs.plan("slice", batch_size=4) is p0
    assert vs.set_slice_index(3) is True and vs.slice_index == 3
    p3 = vs.plan("slice", batch_size=4)
    assert sorted(w for wb in p3 for w in wb.windows) == [3, 7, 11]
    full = vs.plan("full", batch_size=4)
    assert all(len({w % 4 == 3 for w in wb.windows}) == 1 for wb in full)  # full plans are slice-pure for the NEW index


def test_sustained_uptick_slice_form_fallback_and_return():
    # slice form: three rises of complete points + the full set above its previous point -> trigger
    pts = [(1.0, 2.50, 2.60), (1.0, 2.49, 2.60), (1.0, 2.50, 2.60), (1.0, 2.51, 2.61), (1.0, 2.52, 2.61)]
    r = sustained_uptick(pts)
    assert r["mode"] == "slice" and r["trigger"] and r["slice_rises"] == 3 and r["full_rises"] == 1
    # the full set did not rise at its last point: no trigger, whatever the slice series does
    assert not sustained_uptick([(1.0, 2.49, 2.60), (1.0, 2.50, 2.60), (1.0, 2.51, 2.59), (1.0, 2.52, 2.59)])["trigger"]
    # two rises only: no trigger
    assert not sustained_uptick([(1.0, 2.50, 2.60), (1.0, 2.51, 2.61), (1.0, 2.52, 2.61)])["trigger"]
    # one incomplete point in the middle is skipped: it neither counts nor resets the count
    skip = [(1.0, 2.49, 2.60), (1.0, 2.50, 2.60), (0.75, 9.0, 2.60), (1.0, 2.51, 2.61), (1.0, 2.52, 2.61)]
    r = sustained_uptick(skip)
    assert r["mode"] == "slice" and r["trigger"] and r["slice_rises"] == 3
    # two consecutive incomplete evals: fallback to the full-set series alone (3 consecutive full-set rises)
    fb = [(1.0, 2.49, 2.60), (1.0, 2.50, 2.60), (0.75, 2.40, 2.61), (0.75, 2.41, 2.62), (0.75, 2.42, 2.62), (0.75, 2.43, 2.63)]
    r = sustained_uptick(fb)
    assert r["mode"] == "full" and r["incomplete_run"] == 4 and r["full_rises"] == 3 and r["trigger"]
    # full-set series flat at the end: fallback mode, no trigger
    assert not sustained_uptick(fb[:-1] + [(0.75, 2.43, 2.62)])["trigger"]
    # only two full rises: no trigger in fallback mode
    r = sustained_uptick([(0.5, 2.4, 2.60), (0.5, 2.4, 2.61), (0.5, 2.4, 2.62)])
    assert r["mode"] == "full" and r["full_rises"] == 2 and not r["trigger"]
    # a single incomplete point is not yet a fallback
    assert sustained_uptick([(1.0, 2.5, 2.6), (0.5, 2.4, 2.6)])["mode"] == "slice"
    # coverage back to 1: the slice form again, the complete points before the hole still count
    ret = fb + [(1.0, 2.51, 2.63), (1.0, 2.52, 2.63)]
    r = sustained_uptick(ret)
    assert r["mode"] == "slice" and r["slice_rises"] == 3 and r["trigger"]
    # empty / single / no full point yet: never fires
    assert not sustained_uptick([])["trigger"] and not sustained_uptick([(1.0, 2.5, None)])["trigger"]
    assert not sustained_uptick([(1.0, 2.5, None), (1.0, 2.6, None), (1.0, 2.7, None), (1.0, 2.8, None)])["trigger"]
    # nan slice means are ignored
    assert sustained_uptick([(1.0, float("nan"), 2.6), (1.0, 2.5, 2.6)])["complete_points"] == 1


def test_validate_slice_cadence_warnings():
    sliced = [LongValSpec(name="val_mix", seq_len=4096, source="/x", slice_k=28)]
    plain = [LongValSpec(name="val_32k", seq_len=32768, source="/y")]
    ok = LongValCadence(full_every=512, slice_every=128)
    assert validate_slice_cadence(sliced, ok) == []
    assert validate_slice_cadence(plain, LongValCadence(full_every=512)) == []
    assert validate_slice_cadence([], LongValCadence()) == []
    w = validate_slice_cadence(plain, LongValCadence(slice_every=128))
    assert len(w) == 1 and "no MESH_EVAL_VAL_LONG set declares slice=K" in w[0]
    w = validate_slice_cadence([], LongValCadence(slice_every=128))          # no sets at all, cadence armed
    assert len(w) == 1 and "MESH_EVAL_VAL_LONG_SLICE_EVERY=128" in w[0]
    w = validate_slice_cadence(sliced, LongValCadence(full_every=512))
    assert len(w) == 1 and "val_mix" in w[0] and "MESH_EVAL_VAL_LONG_SLICE_EVERY is 0" in w[0]
    w = validate_slice_cadence(sliced, LongValCadence(full_every=500, slice_every=128))
    assert len(w) == 1 and "not a multiple" in w[0]


# ---------------------------------------------------------------------------
# 4. spec parsing round-trip, env overrides, node index ladder, cadence
# ---------------------------------------------------------------------------

def test_spec_parsing_round_trip_with_slice_field_and_env_override():
    raw = "val_mix=4096:http://10.0.1.5:9600/p_km/val_mix_v2.u32.bin:0:packed:slice=28"
    (spec,) = parse_long_val_specs(raw)
    assert spec == LongValSpec(name="val_mix", seq_len=4096, source="http://10.0.1.5:9600/p_km/val_mix_v2.u32.bin",
                               batches=0, packed=True, slice_k=28)
    assert spec.sliced and spec.is_url
    # slice= without the packed field, and with batches only
    (s2,) = parse_long_val_specs("val_mix=4096:/data/val_mix.u32.bin:0:slice=7", default_packed=True)
    assert s2.batches == 0 and s2.packed is True and s2.slice_k == 7
    (s3,) = parse_long_val_specs("val_mix=4096:/data/val_mix.u32.bin:slice=7")
    assert s3.batches == -1 and s3.slice_k == 7 and s3.source == "/data/val_mix.u32.bin"
    # MESH_EVAL_VAL_SLICES overrides (and can switch a set off)
    assert parse_slice_env("val_mix:26, val_32k:0") == {"val_mix": 26, "val_32k": 0}
    assert parse_slice_env("") == {}
    specs = parse_long_val_specs(raw + ",val_32k=32768:/x/val_32k.u32.bin:16:slice=4",
                                 slices=parse_slice_env("val_mix:26,val_32k:0"))
    assert [s.slice_k for s in specs] == [26, 0]
    for bad in ("val_mix=4096:/x:slice=abc", "val_mix=4096:/x:slice=-1"):
        with pytest.raises(ValueError):
            parse_long_val_specs(bad)
    with pytest.raises(ValueError):
        parse_long_val_specs(raw, slices={"val_other": 3})      # names a set that is not configured
    for bad in ("val_mix", "val_mix:3:4", "val_mix:x"):
        with pytest.raises(ValueError):
            parse_slice_env(bad)
    with pytest.raises(ValueError):
        LongValSpec(name="v", seq_len=4, source="/x", slice_k=-2)


def test_slice_index_ladder_prefers_override_then_fleet_node_id():
    assert slice_index_from_env({}) == 0
    assert slice_index_from_env({}, default=9) == 9
    assert slice_index_from_env({"MESH_PX_OUTER_NODE_ID": "17"}) == 17
    assert slice_index_from_env({"MESH_TRUNK_NODE_ID": "3", "MESH_DATA_BOX_ID": "4"}) == 3
    assert slice_index_from_env({"MESH_EVAL_VAL_SLICE_INDEX": "2", "MESH_PX_OUTER_NODE_ID": "17"}) == 2
    with pytest.raises(ValueError):
        slice_index_from_env({"MESH_PX_OUTER_NODE_ID": "n3"})


def test_cadence_modes_full_and_slice():
    specs = [LongValSpec(name="val_mix", seq_len=4096, source="/x", slice_k=28),
             LongValSpec(name="val_32k", seq_len=32768, source="/y")]
    cad = LongValCadence.from_env({"MESH_EVAL_VAL_LONG_FULL_EVERY": "512", "MESH_EVAL_VAL_LONG_SLICE_EVERY": "128"})
    assert cad == LongValCadence(full_every=512, slice_every=128)
    assert cad.modes(128, specs, eval_due=False) == {"val_mix": "slice"}         # unsliced set: nothing
    assert cad.modes(256, specs, eval_due=True) == {"val_mix": "slice"}          # eval step but not a full step
    assert cad.modes(512, specs, eval_due=True) == {"val_mix": "full", "val_32k": "full"}
    assert cad.modes(640, specs, eval_due=False) == {"val_mix": "slice"}
    assert cad.modes(100, specs, eval_due=False) == {}
    assert cad.modes(0, specs, eval_due=False) == {}
    assert cad.modes(700, specs, eval_due=True, final=True) == {"val_mix": "full", "val_32k": "full"}
    with pytest.raises(ValueError):
        LongValCadence.from_env({"MESH_EVAL_VAL_LONG_FULL_EVERY": "x"})
    with pytest.raises(ValueError):
        LongValCadence(full_every=-1)


# ---------------------------------------------------------------------------
# 5. defaults unchanged when the new fields are absent
# ---------------------------------------------------------------------------

def test_defaults_unchanged_without_slice_fields():
    (spec,) = parse_long_val_specs("val_32k=32768:http://10.0.1.5:9600/p3_32k/val_fixed_32k.u32.bin:16")
    assert spec.slice_k == 0 and not spec.sliced
    # the historical plan: file order, full batches, no padding, no members
    plan = plan_window_batches(list(range(24)), batch_size=8)
    assert plan == [WindowBatch(windows=tuple(range(0, 8))), WindowBatch(windows=tuple(range(8, 16))),
                    WindowBatch(windows=tuple(range(16, 24)))]
    assert all(wb.pad == 0 and wb.source is None and wb.in_slice for wb in plan)
    # the historical row: NAME_<suffix> = the plain mean of the batch means, nothing else
    losses = [2.0, 3.0, 4.0]
    assert summarize_window_losses("val_32k", plan, losses, mode="full") == {"val_32k_real": 3.0}
    assert summarize_window_losses("val_32k", plan, losses, mode="full", suffix="surr") == {"val_32k_surr": 3.0}
    # the historical cadence: every set full exactly on the trainer's eval steps
    cad = LongValCadence.from_env({})
    assert cad == LongValCadence()
    for step, due in ((256, True), (300, False), (512, True)):
        assert cad.modes(step, [spec], eval_due=due) == ({"val_32k": "full"} if due else {})
