#!/usr/bin/env python3
"""Cross-host fixed vectors of the trunk outer step under the sealed fixed-order arithmetic.

Every published or signed number must be the same bytes on any processor type, vector width and thread
count. This tool computes, from inputs that are defined by integer arithmetic only (SHAKE-256 streams and
committed offer bytes), what a trunk home publishes, and either writes the expected values (run on the
arm64 Mac) or checks them (any host).

usage: det_vectors.py make  <vectors.json> <offers_smalldebt.json.gz>
       det_vectors.py check <vectors.json> <offers_smalldebt.json.gz> [threads ...]   exit 1 on a difference
       det_vectors.py probe <out.json> <offers_smalldebt.json.gz> [threads ...]       both arithmetics, for det_compare.py

`tests/runtime/test_outer_arithmetic.py` imports the functions below.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import platform
import sys

import numpy as np
import torch

from mesh.runtime.canonical_root import Bounds, Member, canonical_json
from mesh.runtime.trunk_syncer import outer as outer_mod
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import CLS_AVG, CLS_RDA, FragmentClassView, MergeResult, SyncerConfig
from mesh.runtime.trunk_syncer.outer import ControllerState, outer_step
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer, pub_digest, replay
from mesh.runtime.trunk_syncer.wire import KIND_UPDATE, Checkpoint, Envelope, VersionRecord

BOUNDS = Bounds(bounds_id="fx-det", min_quorum_owners=1)
SMALLDEBT = (128, 64, 32, 12, 80)     # rda and avg parameters, block, learners, rounds (the Linux lane's large-debt case)


def sha(b: bytes) -> str:
    return hashlib.sha256(bytes(b)).hexdigest()


def vec(tag: str, n: int, scale: float) -> torch.Tensor:
    """A float32 vector from a SHAKE-256 stream: integers divided by a power of two, then one multiply."""
    raw = np.frombuffer(hashlib.shake_256(tag.encode()).digest(2 * n), dtype="<i2").astype(np.float32)
    return torch.from_numpy(raw / np.float32(32768.0) * np.float32(scale)).clone()


def tensor_sha(t: torch.Tensor) -> str:
    return sha(t.detach().contiguous().view(-1).numpy().tobytes())


def hex_stats(stats: dict) -> dict:
    return {k: (float(v).hex() if isinstance(v, (int, float)) else str(v)) for k, v in sorted(stats.items())}


# ---- the debt scale alone ---------------------------------------------------------------------------------

def debt_scale_cases() -> dict:
    out = {}
    for n in (1, 7, 192, 4099, 400_000, 3_000_001):
        m, d = vec(f"m{n}", n, 0.01), vec(f"d{n}", n, 0.02) + np.float32(0.002)
        exact = float(np.sqrt(np.sum(np.square((m + d).numpy().astype(np.float64)), dtype=np.float64)))
        for frac in (0.9, 0.5, 0.25):
            s = outer_mod.stale_cap_debt_scale_fixed_order(m, d, frac * exact)
            out[f"n{n}_cap{frac}"] = {"s_stale": float(s).hex(), "debt_sha256": tensor_sha(outer_mod._scale(d, s))[:32]}
    m, d = vec("mb", 1000, 0.01), vec("db", 1000, 0.02)
    out["cap_not_binding"] = float(outer_mod.stale_cap_debt_scale_fixed_order(m, d, 10.0)).hex()
    out["momentum_alone_over_cap"] = float(outer_mod.stale_cap_debt_scale_fixed_order(m, d, 1e-6)).hex()
    out["zero_debt"] = float(outer_mod.stale_cap_debt_scale_fixed_order(m, d * 0, 1e-3)).hex()
    return out


# ---- one outer step where the cap binds ---------------------------------------------------------------------

def outer_step_case(n: int, *, arithmetic: int) -> dict:
    """Velocity and debt aligned with the fresh update, past the ramp: the momentum cap, the debt offer cap
    and the combined stale cap all bind. Two steps, so that the second starts from the first one's state."""
    base = vec(f"base{n}", n, 0.01) + np.float32(0.004)
    f = base + vec(f"fn{n}", n, 0.001)
    u = base * np.float32(3.0) + vec(f"un{n}", n, 0.002)
    dd = base * np.float32(2.0) + vec(f"dn{n}", n, 0.002)
    cfg = SyncerConfig(memory_mode="candidate", debt_lane=True, **({"outer_arithmetic": arithmetic} if arithmetic else {}))
    ctl = ControllerState()
    out = {}
    for step_i, version in enumerate((200, 201)):
        merge = MergeResult(cls=CLS_RDA, F=f, Dd=dd, Qbar=f, cons=1.0, N=1.0, amp=1.0, mass=1.0, rho=0.5, n_admitted=4,
                            n_nonzero=4, n_rda=4, density=0.5, is_zero=False, version=version)
        res = outer_step(u, merge, cfg, ctl, version=version, cls=CLS_RDA)
        ctl, u = res.ctl_next, res.u_new
        out[f"step{step_i}"] = {
            "D_sha256": tensor_sha(res.D), "D_exact_sha256": tensor_sha(res.D_exact), "M_sha256": tensor_sha(res.M),
            "u_new_sha256": tensor_sha(res.u_new), "stats": hex_stats(res.stats),
            "controller_sha256": sha(canonical_json(ctl.to_dict())),
        }
        f = f + vec(f"f2{n}", n, 0.0005)
    out["s_stale"] = float.fromhex(out["step0"]["stats"]["s_stale"])
    out["momentum_scale"] = float.fromhex(out["step0"]["stats"]["momentum_scale"])
    out["s_pre"] = float.fromhex(out["step0"]["stats"]["s_pre"])
    return out


# ---- the real home on committed offers ----------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt
        return self.t


class Hub:
    """Stores what the home sends and hands the offers back. Nothing else."""

    def __init__(self):
        self.seq, self.envelopes, self.records, self.checkpoints = 0, [], [], []

    def lease(self, fragment_ids, *, genesis=None, token=None):
        return {"holder": "h0", "term": 1, "token": "tok-1", "ttl_s": 600.0}

    def renew_lease(self, credentials=None, fragment_ids=None):
        return {"holder": "h0", "term": 1, "token": "tok-1", "ttl_s": 600.0}

    def release_lease(self, credentials=None, fragment_ids=None):
        return True

    def submit(self, env, packets):
        self.seq += 1
        self.envelopes.append((self.seq, env, dict(packets)))

    def pull_envelopes(self, fragment_ids, since_seq):
        fset = set(int(f) for f in fragment_ids)
        return [(s, e, p) for s, e, p in self.envelopes if int(e.fragment_id) in fset and int(s) > int(since_seq)]

    def publish(self, record, blob):
        self.records.append((record, bytes(blob or b"")))
        return {"accepted": True, "reason": "accepted"}

    def put_checkpoint(self, ckpt, payloads):
        self.checkpoints.append((ckpt, dict(payloads)))
        return {"accepted": True, "replicas": 2}

    def retain_until(self, fragment_id, version):
        return {"accepted": True}


def views_of(shape=SMALLDEBT):
    n_rda, n_avg, block, _n, _r = shape
    total = n_rda + n_avg
    return {
        CLS_RDA: FragmentClassView(fragment_id=0, cls=CLS_RDA, numel=total, keys=("w_rda",), offsets=(0,), numels=(n_rda,),
                                   shapes=((n_rda,),), block_size=block, value_bits=4),
        CLS_AVG: FragmentClassView(fragment_id=0, cls=CLS_AVG, numel=total, keys=("w_avg",), offsets=(n_rda,), numels=(n_avg,),
                                   shapes=((n_avg,),), block_size=block, value_bits=4),
    }, total


def pub0_of(total: int) -> torch.Tensor:
    """The genesis state from a SHAKE-256 stream: bf16 bit patterns with small exponents (integer arithmetic only)."""
    raw = np.frombuffer(hashlib.shake_256(b"lane-linux det3 pub0").digest(2 * total), dtype="<u2").copy()
    bits = (raw & np.uint16(0x80FF)) | np.uint16(0x3C00)
    return torch.from_numpy(bits.astype(np.int16)).view(torch.bfloat16).clone()


def cfgs(arithmetic: int, shape=SMALLDEBT, **loop_extra):
    block = shape[2]
    cfg = SyncerConfig(H=4, block_size=block, memory_mode="candidate", debt_lane=True, debt_density_ratio=0.25, min_cohort=3,
                       weight_quality_exp=0.0, **({"outer_arithmetic": arithmetic} if arithmetic else {}))
    loop = SyncerLoopConfig(fragments=1, H=4, tau=1, min_cohort=3, quorum_owners=1, small_fleet_cohort=True, dynamic_roster=True,
                            live_roster_rounds=True, fold_at_intake=True, close_budget="10", step_s_init=1.0,
                            weight_quality_exp=0.0, absolute_every=4, **loop_extra)
    return cfg, loop


def _b64(b):
    return base64.b64encode(bytes(b)).decode("ascii")


def _round_offers(rnd):
    return [(Envelope.from_dict(o["env"]), {tuple(k.split("|")): base64.b64decode(v) for k, v in o["pkts"].items()}) for o in rnd]


def home_run(offers: dict, *, arithmetic: int, keep: bool = False, rounds: int | None = None, shape=SMALLDEBT, **loop_extra) -> dict:
    """The real TrunkSyncer (merge, outer step, publish, checkpoint writer) on the committed offer bytes."""
    views, total = views_of(shape)
    n_learners = shape[3]
    rounds = len(offers["rounds"]) if rounds is None else min(int(rounds), len(offers["rounds"]))
    pub0 = pub0_of(total)
    d0 = pub_digest(pub0, views)
    if offers["genesis_digest"] != d0:
        raise SystemExit(f"genesis digest differs from the offers' file: {d0} here")
    cfg, loop = cfgs(arithmetic, shape, **loop_extra)
    roster = {i: Member(incarnation=1, weight=1.0, owner=(i == 1)) for i in range(1, n_learners + 1)}
    tp = {i: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=1024, active_for_mass=True) for i in roster}
    clk, hub = Clock(), Hub()
    st = FragmentSyncState.genesis(0, pub0.clone(), classes=(CLS_RDA, CLS_AVG), digest=d0, views=views)
    home = TrunkSyncer(transport=hub, states={0: st}, roster=dict(roster), throughput=dict(tp), bounds=BOUNDS, run_epoch=0,
                       loop_cfg=loop, cfg=cfg, views={0: views}, clock=clk, code_version="fx-det")
    home.start(clk())
    problem, versions, binds = None, [], 0
    for r in range(rounds):
        made = _round_offers(offers["rounds"][r])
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
        binds += int(any(float(rec.stats.get(f"{c}.s_stale", 1.0)) < 1.0 for c in (CLS_RDA, CLS_AVG)))
        versions.append((int(rec.version), rec.digest, rec.blob_cid, sha(blob), sha(rec.canonical_bytes())))
    summary = {
        "versions": len(versions), "final_digest": st.digest,
        "final_pub_sha256": sha(st.pub.view(torch.int16).numpy().tobytes()),
        "digests_sha256": sha("\n".join(v[1] for v in versions).encode()),
        "blob_cids_sha256": sha("\n".join(v[2] for v in versions).encode()),
        "blobs_sha256": sha("\n".join(v[3] for v in versions).encode()),
        "records_canonical_sha256": sha("\n".join(v[4] for v in versions).encode()),
        "checkpoints_sha256": sha("\n".join(c.hash for c, _p in hub.checkpoints).encode()),
        "checkpoints": len(hub.checkpoints),
    }
    out = {"problem": problem, "versions_where_stale_cap_binds": binds, "summary": summary,
           "blob_cids": [v[2] for v in versions], "digests": [v[1] for v in versions],
           "record_hashes": [v[4] for v in versions]}
    if keep:
        out["records"] = [r for r, _b in hub.records]
        out["checkpoints"] = [hub.checkpoints[0], hub.checkpoints[-1]]
    return out


def packets_of(offers: dict, rounds: int | None = None) -> dict:
    packets = {}
    for rnd in offers["rounds"][:rounds]:
        for o in rnd:
            p = {tuple(k.split("|")): base64.b64decode(v) for k, v in o["pkts"].items()}
            for lane in o["env"]["lanes"]:
                packets[(o["env"]["offer_id"], lane["cls"])] = (p[(lane["cls"], "fresh")], p.get((lane["cls"], "debt"), b""))
    return packets


def replay_records(offers: dict, records, checkpoints, *, arithmetic: int, shape=SMALLDEBT) -> dict:
    """What a home taking over does: checkpoint and records of another home through the real replay()."""
    views, _total = views_of(shape)
    packets = packets_of(offers)
    cfg, _loop = cfgs(arithmetic, shape)
    res = {"last_record_version": int(records[-1].version), "last_record_digest": records[-1].digest}
    for name, (ck, payloads) in (("from_first_checkpoint", checkpoints[0]), ("from_last_checkpoint", checkpoints[-1])):
        try:
            st = replay(ck, payloads, records, packets, cfg=cfg, bounds=BOUNDS, views=views)
            res[name] = {"checkpoint_version": int(ck.version), "replayed_to_version": int(st.version), "digest": st.digest,
                         "equals_last_record": st.digest == records[-1].digest and int(st.version) == int(records[-1].version)}
        except Exception as exc:  # noqa: BLE001 - the refusal is the finding
            res[name] = {"checkpoint_version": int(ck.version), "equals_last_record": False,
                         "error": type(exc).__name__ + ": " + str(exc)[:300]}
    return res


def replay_run(offers: dict, run: dict, *, arithmetic: int) -> dict:
    return replay_records(offers, run["records"], run["checkpoints"], arithmetic=arithmetic)


def dump_run(run: dict) -> dict:
    """Records and the first and last checkpoint of a kept run, as JSON (for the other host's replay)."""
    return {"records": [r.to_dict() for r in run["records"]],
            "checkpoints": [{"ckpt": c.to_dict(), "payloads": {k: _b64(v) for k, v in p.items()}} for c, p in run["checkpoints"]]}


def load_dump(doc: dict):
    records = [VersionRecord.from_dict(r) for r in doc["records"]]
    cks = [(Checkpoint.from_dict(e["ckpt"]), {k: base64.b64decode(v) for k, v in e["payloads"].items()}) for e in doc["checkpoints"]]
    return records, cks


def all_vectors(offers: dict) -> dict:
    run = home_run(offers, arithmetic=1)
    if run["problem"] is not None or run["versions_where_stale_cap_binds"] < 20:
        raise SystemExit(f"home run: {run['problem']} binds {run['versions_where_stale_cap_binds']}")
    return {
        "debt_scale": debt_scale_cases(),
        "outer_step": {str(n): outer_step_case(n, arithmetic=1) for n in (192, 400_000)},
        "home_smalldebt": run["summary"],
        "home_smalldebt_versions_where_stale_cap_binds": run["versions_where_stale_cap_binds"],
    }


def probe(offers: dict, threads_list) -> dict:
    """Both arithmetics at each thread count: what the library arithmetic (0, the default) and the
    fixed-order arithmetic (1) give on this host. Compared across hosts by det_compare.py."""
    doc = {"machine": platform.machine(), "torch": torch.__version__, "numpy": np.__version__, "runs": {}}
    for threads in threads_list:
        torch.set_num_threads(threads)
        for arithmetic in (0, 1):
            run = home_run(offers, arithmetic=arithmetic)
            doc["runs"][f"a{arithmetic}_t{threads}"] = {
                "outer_step": {str(n): outer_step_case(n, arithmetic=arithmetic) for n in (192, 400_000, 3_000_001)},
                "home": {k: run[k] for k in ("problem", "versions_where_stale_cap_binds", "summary", "blob_cids", "digests",
                                             "record_hashes")},
            }
    return doc


def main(argv):
    mode, path, offers_path = argv[0], argv[1], argv[2]
    offers = json.loads(gzip.decompress(open(offers_path, "rb").read()))
    if mode == "probe":
        json.dump(probe(offers, [int(x) for x in argv[3:]] or [1, 4, 8]), open(path, "w"), indent=1, sort_keys=True)
        print("written", path)
        return 0
    if mode == "make":
        doc = all_vectors(offers)
        doc["made_on"] = {"machine": platform.machine(), "torch": torch.__version__, "numpy": np.__version__}
        json.dump(doc, open(path, "w"), indent=1, sort_keys=True)
        print("written", path)
        return 0
    want = json.load(open(path))
    bad = []
    for threads in [int(x) for x in argv[3:]] or [torch.get_num_threads()]:
        torch.set_num_threads(threads)
        got = all_vectors(offers)
        for key in ("debt_scale", "outer_step", "home_smalldebt"):
            ok = got[key] == want[key]
            print(json.dumps({"machine": platform.machine(), "torch": torch.__version__, "numpy": np.__version__,
                              "threads": threads, "vector": key, "equal": ok}))
            if not ok:
                bad.append((threads, key))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
