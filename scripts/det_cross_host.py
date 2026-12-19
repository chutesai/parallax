#!/usr/bin/env python3
"""Cross-host runs of the trunk home on the same offer bytes (label determinism, items (i) and (ii)).

usage: det_cross_host.py gen    <case> <offers.json.gz> [variant, default A]           (ONE host, once)
       det_cross_host.py run    <case> <variant> <arithmetic> <threads> <offers.json.gz> <out.json> <dump.json>
       det_cross_host.py replay <case> <arithmetic> <threads> <offers.json.gz> <another run's dump.json> <out.json>
       det_cross_host.py real   <capture root> <arithmetic> <threads> <out.json> [max offers]
       det_cross_host.py compare <a.json> <b.json> ...                                   exit 1 on a difference

`gen` makes learners' offers with the real packet encoder from SHAKE-256 streams (no library random
generator) with the home in the loop, and writes the offer bytes; `run` feeds those bytes to the real
TrunkSyncer on this host and writes every version's content id, digest, record bytes hash, the checkpoints'
hashes, and (dump) the records and the first and last checkpoint; `replay` is what a successor home does
with another host's dump: the real replay() from the first and from the last checkpoint. `real` puts each
captured real offer (mesh.guards.offer_capture files) through the home's engine (merge, outer step,
publish) on a state made from a SHAKE-256 stream.

case:    caps_small  128 + 64 parameters, blocks of 32, 12 learners, 200 rounds
         caps_big    300,000 + 100,000 parameters, blocks of 4096, 6 learners, 200 rounds
         guards      4,096 + 2,048 parameters, blocks of 256, 12 learners, 60 rounds, variant G only: four
                     learners give the update guards something to decide
         guards_honest  the same with twelve alike learners, 20 rounds (the guards decide nothing)
         (caps_*: a persistent common direction and a large aligned debt lane, so that the momentum cap, the
         debt offer cap and the combined stale cap bind; the counts are in the output)
variant: A fold at intake, the standard 4-bit blob
         B no fold at intake, sealed exact publication
         C sealed exact publication, published directly (no 4-bit quantiser)
         Z as B, through zstd level 3 pinned to zstandard:1.6.0 (needs that library)
         G as A with the update guards attached to the home
         H as G without the fold at intake
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import importlib.util
import json
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("det_vectors", ROOT / "scripts" / "det_vectors.py")
DV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DV)

from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, SyncerConfig, encode_class_packets  # noqa: E402
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, TrunkSyncer, pub_digest  # noqa: E402
from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, Envelope, LanePacket, cid_of  # noqa: E402

CASES = {"caps_small": (128, 64, 32, 12, 200), "caps_big": (300_000, 100_000, 4096, 6, 200),
         "guards": (4096, 2048, 256, 12, 60), "guards_honest": (4096, 2048, 256, 12, 20)}
VARIANTS = {
    "A": {"fold_at_intake": True},
    "B": {"fold_at_intake": False, "exact_publication": True},
    "C": {"fold_at_intake": False, "exact_publication": True, "publication_direct": True},
    "Z": {"fold_at_intake": False, "exact_publication": True, "publication_zstd_level": 3},
    "G": {"fold_at_intake": True, "guards": True},
    "H": {"fold_at_intake": False, "guards": True},
}


def make_guard():
    """The trusted side's update guards (norm screen and clip, direction weight, duplicates), with a fixed
    seed so that two hosts are asked the same question."""
    from mesh.control.update_guards import UpdateGuardsPolicy, default_policy
    from mesh.guards.engine import TrunkUpdateGuard

    pol = UpdateGuardsPolicy.from_sealed(default_policy(aggregation_mode="norm_clipped_mean", density_tolerance_ppm=1_500_000,
                                                        young_ramp_rounds=0))
    return TrunkUpdateGuard(pol, secret_seed=b"\x07" * 32)


def _role(case: str, node_id: int):
    """In the `guards` case four of the twelve learners give the guards something to decide: one sends five
    times the norm, one forty times, one the opposite direction, one a copy of learner 1's values."""
    if case != "guards":
        return 1.0, 1.0, node_id
    return {9: (5.0, 1.0, 9), 10: (40.0, 1.0, 10), 11: (1.0, -1.0, 11), 12: (1.0, 1.0, 1)}.get(node_id, (1.0, 1.0, node_id))

ZLIB = "zstandard:1.6.0"


def host() -> dict:
    return {"machine": platform.machine(), "torch": torch.__version__, "numpy": np.__version__,
            "python": sys.version.split()[0], "threads": torch.get_num_threads()}


def build_offer(case, node_id, version, base_digest, views, r):
    """One learner's offer from SHAKE-256 streams, through the real packet encoder."""
    lanes, pkts = [], {}
    for cls in sorted(views):
        v = views[cls]
        n = v.class_numel
        base = DV.vec(f"{case} base {cls}", n, 1.0)
        gain, sign, src = _role(case, node_id)
        raw_d = base * np.float32(0.02) + DV.vec(f"{case} d {cls} {r} {src}", n, 0.01) + np.float32(0.005)
        raw_d = raw_d * np.float32(gain * sign)
        g_norm = float(np.sqrt(np.sum(np.square(raw_d.numpy().astype(np.float64)), dtype=np.float64)))
        unit = raw_d / np.float32(g_norm) if (v.is_unit_domain and g_norm > 0) else raw_d
        dens = 0.125 if case.startswith("guards") else 0.5     # the guards check the density against the schedule (0.125)
        fresh = encode_class_packets([unit], v, density=dens, box_id=node_id, boundary_index=version + 1, applied_seq=version)
        raw_e = base * np.float32(0.05) + DV.vec(f"{case} e {cls} {r} {node_id}", n, 0.03) + np.float32(0.015)
        e_norm = float(np.sqrt(np.sum(np.square(raw_e.numpy().astype(np.float64)), dtype=np.float64)))
        debt = encode_class_packets([raw_e], v, density=dens / 2, box_id=node_id, boundary_index=version + 1, semantic="debt",
                                    applied_seq=version)
        lanes.append(LanePacket(cls=cls, g_norm=g_norm, e_norm=e_norm, fresh_cid=cid_of(fresh), debt_cid=cid_of(debt),
                                fresh_bytes=len(fresh), debt_bytes=len(debt)))
        pkts[(cls, "fresh")], pkts[(cls, "debt")] = fresh, debt
    env = Envelope(run_epoch=0, term=1, fragment_id=0, version=version, node_id=node_id, incarnation=1,
                   offer_id=f"off-n{node_id}-v{version}-r{r}", c_tokens=1024 * (1 + node_id % 4), c_steps=4,
                   base_digest=base_digest, lanes=tuple(lanes), step_s=1.0, density=dens)
    return env, pkts


def gen(case: str, offers_path: str, variant: str = "A") -> None:
    """The home in the loop (fixed-order arithmetic): each round's offers are made for the state the
    previous round published. Variants A, B and Z publish the same states, so they share one offers file;
    variant C (direct publication) publishes other states and needs its own (`gen <case> <file> C`)."""
    shape = CASES[case]
    views, total = DV.views_of(shape)
    n_learners, rounds = shape[3], shape[4]
    pub0 = DV.pub0_of(total)
    d0 = pub_digest(pub0, views)
    loop_extra = dict(VARIANTS[variant])
    use_guards = bool(loop_extra.pop("guards", False))
    cfg, loop = DV.cfgs(1, shape, **{k: v for k, v in loop_extra.items() if k != "fold_at_intake"})
    if not loop_extra.get("fold_at_intake", True):
        from dataclasses import replace
        loop = replace(loop, fold_at_intake=False)
    from mesh.runtime.canonical_root import Member
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    roster = {i: Member(incarnation=1, weight=1.0, owner=(i == 1)) for i in range(1, n_learners + 1)}
    tp = {i: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=1024, active_for_mass=True) for i in roster}
    clk, hub = DV.Clock(), DV.Hub()
    st = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA, CLS_AVG), digest=d0, views=views)
    home = TrunkSyncer(transport=hub, states={0: st}, roster=dict(roster), throughput=dict(tp), bounds=DV.BOUNDS, run_epoch=0,
                       loop_cfg=loop, cfg=cfg, views={0: views}, clock=clk, code_version="fx-det",
                       **({"update_guards": make_guard()} if use_guards else {}))
    home.start(clk())
    offers = {"genesis_digest": d0, "case": case, "made_with_variant": variant, "rounds": []}
    for r in range(rounds):
        order = list(range(1, n_learners + 1))
        random.Random(1000 + r).shuffle(order)
        made = [build_offer(case, i, st.version, st.digest, views, r) for i in order]
        offers["rounds"].append([{"env": e.to_dict(), "pkts": {f"{c}|{k}": base64.b64encode(v).decode() for (c, k), v in p.items()}}
                                 for e, p in made])
        for env, pkts in made:
            hub.submit(env, pkts)
        recs = home.tick(clk.advance(16.0))
        if len(recs) != 1 or recs[0].kind != KIND_UPDATE:
            raise SystemExit(f"round {r}: {[(x.kind, x.reason) for x in recs]}")
        if use_guards and r < 3:
            print(json.dumps({"round": r, "dispositions": sorted({c.disposition for c in recs[0].contributors}),
                              "guard_stats": {k: v for k, v in recs[0].stats.items() if "guard" in k}}, sort_keys=True)[:900])
    raw = json.dumps(offers).encode()
    with open(offers_path, "wb") as f:
        f.write(gzip.compress(raw, 1, mtime=0))
    print(json.dumps({"written": offers_path, "rounds": rounds, "json_bytes": len(raw), "sha256": DV.sha(raw)}))


def _load(offers_path):
    return json.loads(gzip.decompress(open(offers_path, "rb").read()))


def run(case, variant, arithmetic, threads, offers_path, out_path, dump_path) -> None:
    torch.set_num_threads(threads)
    offers = _load(offers_path)
    extra = dict(VARIANTS[variant])
    home_extra = {}
    if variant == "Z":
        home_extra["zlib"] = ZLIB
    res = home_run(offers, arithmetic=arithmetic, shape=CASES[case], loop_extra=extra, **home_extra)
    doc = {"host": host(), "case": case, "variant": variant, "arithmetic": arithmetic,
           "offers_sha256": DV.sha(gzip.decompress(open(offers_path, "rb").read())), **{k: v for k, v in res.items() if k not in ("records", "checkpoints")}}
    json.dump(doc, open(out_path, "w"), indent=1, sort_keys=True)
    json.dump(DV.dump_run(res), open(dump_path, "w"))
    print(json.dumps({"host": doc["host"], "case": case, "variant": variant, "arithmetic": arithmetic, "problem": res["problem"],
                      "summary": res["summary"], "caps": res["caps"]}))


def home_run(offers, *, arithmetic, shape, loop_extra, zlib=""):
    """det_vectors.home_run with the counts of the versions in which each cap binds."""
    views, total = DV.views_of(shape)
    n_learners = shape[3]
    pub0 = DV.pub0_of(total)
    d0 = pub_digest(pub0, views)
    if offers["genesis_digest"] != d0:
        raise SystemExit("genesis digest differs from the offers' file")
    loop_extra = dict(loop_extra)
    use_guards = bool(loop_extra.pop("guards", False))
    cfg, loop = DV.cfgs(arithmetic, shape, **{k: v for k, v in loop_extra.items() if k != "fold_at_intake"})
    if not loop_extra.get("fold_at_intake", True):
        from dataclasses import replace
        loop = replace(loop, fold_at_intake=False)
    from mesh.runtime.canonical_root import Member
    from mesh.runtime.trunk_syncer.admission import ThroughputClass
    roster = {i: Member(incarnation=1, weight=1.0, owner=(i == 1)) for i in range(1, n_learners + 1)}
    tp = {i: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=1024, active_for_mass=True) for i in roster}
    clk, hub = DV.Clock(), DV.Hub()
    st = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA, CLS_AVG), digest=d0, views=views)
    home = TrunkSyncer(transport=hub, states={0: st}, roster=dict(roster), throughput=dict(tp), bounds=DV.BOUNDS, run_epoch=0,
                       loop_cfg=loop, cfg=cfg, views={0: views}, clock=clk, code_version="fx-det",
                       **({"update_guards": make_guard()} if use_guards else {}))
    if zlib:
        home.engine.publication_zstd_library = zlib
    home.start(clk())
    problem, versions, guard_rows = None, [], []
    caps = {"momentum_cap": 0, "debt_offer_cap": 0, "stale_cap": 0, "all_three": 0}
    for r, rnd in enumerate(offers["rounds"]):
        made = DV._round_offers(rnd)
        if made[0][0].base_digest != st.digest:
            problem = f"round {r}: the offers were made for base {made[0][0].base_digest} and this home is at {st.digest}"
            break
        for env, pkts in made:
            hub.submit(env, pkts)
        recs = home.tick(clk.advance(16.0))
        if len(recs) != 1 or recs[0].kind != KIND_UPDATE:
            problem = f"round {r}: {[(x.kind, x.reason) for x in recs]}"
            break
        rec, blob = hub.records[-1]
        hit = {"momentum_cap": False, "debt_offer_cap": False, "stale_cap": False}
        for c in (CLS_RDA, CLS_AVG):
            hit["momentum_cap"] |= float(rec.stats.get(f"{c}.momentum_scale", 1.0)) < 1.0
            hit["debt_offer_cap"] |= float(rec.stats.get(f"{c}.s_pre", 1.0)) < 1.0
            hit["stale_cap"] |= float(rec.stats.get(f"{c}.s_stale", 1.0)) < 1.0
        for k, v in hit.items():
            caps[k] += int(v)
        caps["all_three"] += int(all(hit.values()))
        versions.append((int(rec.version), rec.digest, rec.blob_cid, DV.sha(blob), DV.sha(rec.canonical_bytes())))
        if use_guards:
            for c in rec.contributors:
                guard_rows.append([int(rec.version), int(c.node_id), str(c.disposition), float(c.weight).hex(),
                                   {k: (float(v).hex() if isinstance(v, (int, float)) else str(v))
                                    for k, v in sorted((getattr(c, "per_class", None) or {}).items())} if False else
                                   json.dumps(c.to_dict() if hasattr(c, "to_dict") else str(c), sort_keys=True, default=str)])
    summary = {
        "versions": len(versions), "final_digest": st.digest,
        "final_pub_sha256": DV.sha(st.pub.view(torch.int16).numpy().tobytes()),
        "checkpoints": len(hub.checkpoints),
    }
    if use_guards:
        dispositions: dict = {}
        for row in guard_rows:
            dispositions[row[2]] = dispositions.get(row[2], 0) + 1
        summary["guard_dispositions"] = dispositions
        summary["guard_rows_sha256"] = DV.sha(json.dumps(guard_rows, sort_keys=True).encode())
        summary["guard_rows_with_a_clip_or_weight"] = sum(1 for row in guard_rows if "guard_" in row[4])
    return {"problem": problem, "caps": caps, "summary": summary, "guard_rows": guard_rows,
            "blob_cids": [v[2] for v in versions], "blob_sha256": [v[3] for v in versions], "digests": [v[1] for v in versions],
            "record_hashes": [v[4] for v in versions], "checkpoint_hashes": [c.hash for c, _p in hub.checkpoints],
            "records": [r for r, _b in hub.records],
            "checkpoints": [hub.checkpoints[0], hub.checkpoints[-1]] if hub.checkpoints else []}


def replay_cmd(case, arithmetic, threads, offers_path, dump_path, out_path) -> None:
    torch.set_num_threads(threads)
    offers = _load(offers_path)
    records, cks = DV.load_dump(json.load(open(dump_path)))
    res = DV.replay_records(offers, records, cks, arithmetic=arithmetic, shape=CASES[case])
    res.update({"host": host(), "case": case, "configured_arithmetic": arithmetic, "dump": Path(dump_path).name,
                "records": len(records),
                "record_pins": sorted({str(r.stats.get("outer_arithmetic")) for r in records})})
    json.dump(res, open(out_path, "w"), indent=1, sort_keys=True)
    print(json.dumps(res, sort_keys=True))


def real(capture_root, arithmetic, threads, out_path, max_offers=0) -> None:
    """Each captured real offer through the engine (merge, outer step, publish) on a SHAKE-256 state; for a
    fragment captured at two versions, the second on the state the first left."""
    torch.set_num_threads(threads)
    from dataclasses import replace

    from mesh.guards.offer_capture import envelope_from_header, read_captured_offer, read_views
    from mesh.runtime.canonical_root import canonical_json
    from mesh.runtime.trunk_syncer import successor
    from mesh.runtime.trunk_syncer.admission import Cohort
    from mesh.runtime.trunk_syncer.syncer import SyncerEngine, apply_candidate

    env = dict(successor.COMMON)
    env.update(successor.HOME)
    cfg = SyncerConfig.from_env(env)
    if arithmetic:
        cfg = replace(cfg, outer_arithmetic=arithmetic)
    engine = SyncerEngine(cfg=cfg, bounds=DV.BOUNDS)
    root = Path(capture_root)
    by_frag: dict = {}
    for path in sorted(root.glob("home-*/f*/v*/*.offer")):
        by_frag.setdefault(int(path.parent.parent.name[1:]), []).append(path)
    doc = {"host": host(), "arithmetic": arithmetic, "offers": []}
    done = 0
    for fid in sorted(by_frag):
        views = read_views(by_frag[fid][0].parent.parent.parent, fid)
        numel = max(int(v.numel) for v in views.values())
        raw = np.frombuffer(hashlib.shake_256(f"determinism real pub0 {fid}".encode()).digest(2 * numel), dtype="<u2").copy()
        bits = (raw & np.uint16(0x80FF)) | np.uint16(0x3C00)
        pub0 = torch.from_numpy(bits.astype(np.int16)).view(torch.bfloat16).clone()
        st = FragmentSyncState.genesis(fid, pub0, classes=tuple(sorted(views)), digest=pub_digest(pub0, views), views=views)
        for path in sorted(by_frag[fid], key=lambda p: int(p.parent.name[1:])):
            if max_offers and done >= max_offers:
                break
            ver = int(path.parent.name[1:])
            header, blobs = read_captured_offer(path)
            e = envelope_from_header(header)
            packets = {(e.offer_id, ln.cls): (blobs.get(f"{ln.cls}.fresh", b""), blobs.get(f"{ln.cls}.debt", b"")) for ln in e.lanes}
            cohort = Cohort(fragment_id=fid, version=ver, envelopes=(e,), packets=packets,
                            weights={e.offer_id: float(header["weight"])}, owners=0)
            st.version = ver
            c = engine.compute(st, cohort, version=ver + 1, views=views, w_full=float(header["weight"]))
            row = {"fragment": fid, "offer_version": ver, "offer_file_sha256": DV.sha(path.read_bytes()), "numel": numel,
                   "halt": c.halt}
            if c.halt is None:
                pub = c.publication
                row.update({
                    "blob_cid": cid_of(pub.blob), "blob_bytes": len(pub.blob), "digest": str(pub.digest),
                    "pub_new_sha256": DV.sha(pub.pub_new.reshape(-1).view(torch.int16).numpy().tobytes()),
                    "u_new_sha256": {cls: DV.tensor_sha(s.u_new) for cls, s in sorted(c.steps.items())},
                    "step_stats": {cls: DV.hex_stats(s.stats) for cls, s in sorted(c.steps.items())},
                    "pub_stats": DV.hex_stats(pub.stats), "delta_stats": DV.hex_stats(c.delta),
                    "controller_sha256": DV.sha(canonical_json(c.ctl_new.to_dict())),
                })
                st.pub, st.digest = pub.pub_new, str(pub.digest)
                st.u = {cls: s.u_new for cls, s in c.steps.items()} | {k: v for k, v in st.u.items() if k not in c.steps}
                st.ctl = c.ctl_new
            doc["offers"].append(row)
            done += 1
            print(json.dumps({k: row.get(k) for k in ("fragment", "offer_version", "halt", "blob_cid", "digest")}), flush=True)
    json.dump(doc, open(out_path, "w"), indent=1, sort_keys=True)


def compare(paths) -> int:
    docs = [(p, json.load(open(p))) for p in paths]
    bad = 0
    ref_p, ref = docs[0]
    for p, d in docs:
        h = d.get("host", {})
        print(f"{Path(p).name}: {h.get('machine')} torch {h.get('torch')} numpy {h.get('numpy')} threads {h.get('threads')}"
              + (f" problem {d.get('problem')} caps {d.get('caps')}" if "caps" in d else ""))
    if "offers" in ref:   # real offers
        for p, d in docs[1:]:
            diff = [(a["fragment"], a["offer_version"], k) for a, b in zip(ref["offers"], d["offers"]) for k in a if a[k] != b.get(k)]
            n = len(ref["offers"])
            print(f"   {Path(p).name} against {Path(ref_p).name}: {n} real offers; rows with any difference: "
                  f"{len({(f, v) for f, v, _k in diff})}; fields: {sorted({k for _f, _v, k in diff})}")
            bad += int(bool(diff) or len(d["offers"]) != n)
    else:
        for field in ("blob_cids", "blob_sha256", "digests", "record_hashes", "checkpoint_hashes") + (("guard_rows",) if ref.get("guard_rows") else ()):
            for p, d in docs[1:]:
                n = sum(1 for a, b in zip(ref[field], d[field]) if a != b) + abs(len(ref[field]) - len(d[field]))
                print(f"   {field}: {Path(p).name} against {Path(ref_p).name}: {len(ref[field])} entries, {n} differ")
                bad += int(n > 0)
    print("IDENTICAL" if not bad else f"DIFFERENT in {bad} comparisons")
    return 1 if bad else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "gen":
        gen(a[1], a[2], *(a[3:4]))
    elif a[0] == "run":
        run(a[1], a[2], int(a[3]), int(a[4]), a[5], a[6], a[7])
    elif a[0] == "replay":
        replay_cmd(a[1], int(a[2]), int(a[3]), a[4], a[5], a[6])
    elif a[0] == "real":
        real(a[1], int(a[2]), int(a[3]), a[4], int(a[5]) if len(a) > 5 else 0)
    elif a[0] == "compare":
        sys.exit(compare(a[1:]))
    else:
        raise SystemExit(__doc__)
