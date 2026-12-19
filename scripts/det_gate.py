#!/usr/bin/env python3
"""The cross-host gate: fixed vectors for every published or signed artefact kind.

Rule (docs/ops/dynamic_fleet/CONTRACTS.md, "Fixed-order arithmetic"): every scalar that reaches published
or signed bytes is computed with fixed-order double-precision reductions; no library reduction, no
thread-dependent order. This tool computes each artefact kind from inputs defined by integer arithmetic
(SHAKE-256 streams, committed offer bytes) and either writes the expected values (on the arm64 Mac) or
checks them (any host). `tests/runtime/test_cross_host_gate.py` checks the committed file
`tests/fixtures/determinism/gate_vectors.json` on whatever host it runs on.

usage: det_gate.py make  <gate_vectors.json> <fixtures dir>
       det_gate.py check <gate_vectors.json> <fixtures dir> [threads ...]     exit 1 on a difference

Kinds: sum_rule (the written pairwise order against the helper), trunk_version (the real home on committed
offers where every cap binds: content ids, digests, record bytes, checkpoints), guard_decisions (the real
home with the update guards attached), router_round (the router fragment's mean and its exact delta),
exact_delta, compressed_container (only with the pinned zstd library, else reported as not checked),
record_proof (the canonical record bytes, the signature preimage and a signature made with a test key).
expert_version (an owner's folds under the sealed fixed-order fold arithmetic and its independent check).
Not on this base: a signed term.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DV = _load("det_vectors")
DC = _load("det_cross_host")
ZLIB = "zstandard:1.6.0"
THREADS = (1, 4, 8)


# ---- the rule itself --------------------------------------------------------------------------------------

def pairwise_reference(a, lo: int, n: int) -> float:
    """The order of additions of the fixed-order sum, written out (CONTRACTS.md): fewer than 8 numbers one
    after the other from zero; up to 128 through eight running sums combined as
    ((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7)) and then the numbers left over one by one; more than 128 split in
    two halves, the first of n/2 rounded down to a multiple of 8, each half summed by this rule."""
    if n < 8:
        res = 0.0
        for i in range(n):
            res += a[lo + i]
        return res
    if n <= 128:
        r = [a[lo + j] for j in range(8)]
        i = 8
        while i < n - (n % 8):
            for j in range(8):
                r[j] += a[lo + i + j]
            i += 8
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        while i < n:
            res += a[lo + i]
            i += 1
        return res
    n2 = n // 2
    n2 -= n2 % 8
    return pairwise_reference(a, lo, n2) + pairwise_reference(a, lo + n2, n - n2)


def sum_rule() -> dict:
    """f64_dot and f64_norm against the written rule, on float32 inputs, at many lengths."""
    import math

    from mesh.runtime.trunk_syncer.merge import f64_dot, f64_norm, f64_sum

    out, mismatches = {}, 0
    for n in list(range(0, 300)) + [1000, 4099, 65537, 100_001]:
        a, b = DV.vec(f"sum a {n}", n, 0.37), DV.vec(f"sum b {n}", n, 2.5)
        prod = (a.numpy().astype(np.float64) * b.numpy().astype(np.float64)).tolist()
        sq = (a.numpy().astype(np.float64) * a.numpy().astype(np.float64)).tolist()
        want_dot = 0.0 + pairwise_reference(prod, 0, n)
        want_norm = math.sqrt(0.0 + pairwise_reference(sq, 0, n))
        got_dot, got_norm = f64_dot(a, b), f64_norm(a)
        mismatches += int(got_dot != want_dot) + int(got_norm != want_norm)
        mismatches += int(f64_dot(a.numpy(), b.numpy()) != want_dot)      # arrays are taken the same way
        mismatches += int(f64_sum(a) != 0.0 + pairwise_reference(a.numpy().astype(np.float64).tolist(), 0, n))
        if n in (0, 1, 7, 8, 9, 127, 128, 129, 255, 299, 1000, 4099, 65537, 100_001):
            out[str(n)] = [float(got_dot).hex(), float(got_norm).hex()]
    out["lengths_where_the_helper_differs_from_the_written_rule"] = mismatches
    return out


# ---- the router fragment ------------------------------------------------------------------------------------

def router_rounds(rounds: int = 24, boxes: int = 13, rows: int = 256, cols: int = 96) -> dict:
    """The router fragment: each round the engine publishes the mean of the learners' snapshots (bf16), as
    a whole snapshot and as its exact delta; the next round starts from the published state."""
    from mesh.runtime.canonical_root import canonical_json
    from mesh.runtime.coupled_sparse_rda import TensorFragmentView
    from mesh.runtime.trunk_syncer import router_avg as R
    from mesh.runtime.trunk_syncer.admission import Cohort
    from mesh.runtime.trunk_syncer.learner import FragmentLayout
    from mesh.runtime.trunk_syncer.merge import SyncerConfig, class_views
    from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerEngine
    from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket, cid_of

    name = "layers.0.router.gate.weight"
    before = os.environ.get("MESH_TRUNK_ROUTER_FAMILY")
    os.environ["MESH_TRUNK_ROUTER_FAMILY"] = "1"
    try:
        param = torch.nn.Parameter(torch.zeros(rows, cols))
        layout = FragmentLayout.from_views(0, [TensorFragmentView(name)], {name: param})
        views = class_views(layout)
        n = rows * cols
        pub0 = DV.pub0_of(n)
        st = FragmentSyncState.genesis(0, pub0.clone(), classes=(R.FAMILY,), views=views)
        out = {"genesis_digest": st.digest, "rounds": []}
        for mode in ("", "auto"):
            pub, version, digest = pub0.clone(), 0, st.digest
            engine = SyncerEngine(cfg=SyncerConfig(outer_arithmetic=1), bounds=DV.BOUNDS)
            engine.router_delta = mode
            state = FragmentSyncState.genesis(0, pub.clone(), classes=(R.FAMILY,), views=views)
            rows_out = []
            for r in range(rounds):
                envs, packets = [], {}
                for node in range(boxes):
                    snap = pub.float() + DV.vec(f"router {r} {node}", n, 0.004) + np.float32(0.0005 * ((node % 3) - 1))
                    kw = dict(run_epoch=0, term=1, fragment_id=0, version=version, node_id=node, incarnation=1,
                              offer_id=f"{node}-{r}")
                    blob = R.encode(snap, **kw, keys=list(layout.key_order))
                    lane = LanePacket(R.FAMILY, 1.0, 0.0, cid_of(blob), "", len(blob), 0)
                    envs.append(Envelope(**kw, c_tokens=24 * (node + 1), c_steps=24, base_digest=digest, lanes=(lane,)))
                    packets[(f"{node}-{r}", R.FAMILY)] = (blob, b"")
                cohort = Cohort(fragment_id=0, version=version, envelopes=tuple(envs), packets=packets,
                                weights={e.offer_id: 1.0 for e in envs}, owners=0)
                cand = engine.compute(state, cohort, version=version + 1, views=views)
                if cand.halt is not None:
                    raise SystemExit(f"router round {r}: halt {cand.halt}")
                p = cand.publication
                rows_out.append([cid_of(p.blob), str(p.digest), DV.sha(canonical_json(DV.hex_stats(cand.delta)))])
                pub, version, digest = p.pub_new.reshape(-1), version + 1, str(p.digest)
                state.pub, state.version, state.digest = pub.clone(), version, digest
            out["rounds"].append({"router_delta": mode, "blob_cids_sha256": DV.sha("\n".join(x[0] for x in rows_out).encode()),
                                  "digests_sha256": DV.sha("\n".join(x[1] for x in rows_out).encode()),
                                  "stats_sha256": DV.sha("\n".join(x[2] for x in rows_out).encode()),
                                  "final_digest": digest, "versions": len(rows_out)})
        return out
    finally:
        if before is None:
            os.environ.pop("MESH_TRUNK_ROUTER_FAMILY", None)
        else:
            os.environ["MESH_TRUNK_ROUTER_FAMILY"] = before


# ---- exact delta and the compressed container ---------------------------------------------------------------

def _delta_states(n: int = 400_003):
    raw = np.frombuffer(hashlib.shake_256(b"determinism gate old").digest(2 * n), dtype="<u2").copy()
    raw &= np.uint16(0xBFFF)
    old = raw.astype("<i2")
    pick = np.frombuffer(hashlib.shake_256(b"determinism gate pick").digest(n), dtype=np.uint8)
    step = np.frombuffer(hashlib.shake_256(b"determinism gate step").digest(n), dtype=np.int8).astype(np.int16)
    new = old.copy()
    small = pick < 12
    new[small] = old[small] + (step[small] >> 4)
    big = pick == 200
    new[big] = old[big] + step[big] * 5
    new[(new & 0x7F80) == 0x7F80] = 0
    return (torch.from_numpy(old.astype(np.int16)).view(torch.bfloat16), torch.from_numpy(new.astype(np.int16)).view(torch.bfloat16))


def exact_delta_vectors() -> dict:
    from mesh.runtime.trunk_syncer import exact_delta
    from mesh.runtime.trunk_syncer.wire import cid_of

    old, new = _delta_states()
    blob = exact_delta.encode(old, new)
    return {"old_sha256": DV.tensor_sha(old.view(torch.int16)), "new_sha256": DV.tensor_sha(new.view(torch.int16)),
            "bytes": len(blob), "cid": cid_of(blob), "changed": int(exact_delta.changed_count(blob)),
            "apply_gives_new": bool(torch.equal(exact_delta.apply(old, blob).view(torch.int16), new.view(torch.int16)))}


def container_vectors() -> dict | None:
    """The published container under the pinned zstd library; None on a host that has another zstd (such a
    host refuses to publish under the pin: checked by the pin's own tests)."""
    from mesh.runtime.trunk_syncer import exact_delta, zblob
    from mesh.runtime.trunk_syncer.wire import cid_of

    if zblob.library_identity() != ZLIB:
        return None
    old, new = _delta_states()
    blob = exact_delta.encode(old, new)
    out = {}
    for level in (1, 3, 9, 19):
        z = zblob.wrap(blob, level, library=ZLIB)
        out[str(level)] = {"bytes": len(z), "cid": cid_of(z), "unwrap_gives_delta": zblob.unwrap(z, numel=int(old.numel())) == blob}
    return out


# ---- the signed record ------------------------------------------------------------------------------------

def record_proof() -> dict:
    """A version record with float statistics: its canonical bytes, its hash, the signature preimage and a
    signature made with a TEST key derived from a public string (ed25519 signatures are deterministic)."""
    from mesh.runtime.backbone import trunk_auth as TA
    from mesh.runtime.trunk_syncer.wire import ACCEPTED, KIND_UPDATE, Contributor, VersionRecord

    stats = {"w_full": 24576.0, "rda.s_stale": float.fromhex("0x1.b4b4b40000000p-1"), "agg_rms": 1.2345678901234567e-05,
             "pub.rms": 0.1 + 0.2, "outer_arithmetic": 1.0, "rda.rho": 1e-300, "avg.F_norm": 123456789.12345679}
    contributors = tuple(Contributor(node_id=i, incarnation=1, offer_id=f"o{i}", c_tokens=1024 * i, c_steps=4, weight=1024.0 * i,
                                     per_class={"rda": {"g_norm": 0.1 * i, "e_norm": 1.0 / (3.0 * i), "n_used": 0.7, "s_debt": 1.0}},
                                     disposition=ACCEPTED, step_s=1.0 / 3.0, density=0.125) for i in (1, 2, 3))
    rec = VersionRecord(run_epoch=0, term=3, fragment_id=5, version=17, kind=KIND_UPDATE, reason="",
                        digest="aa" * 16, prev_digest="bb" * 16, blob_cid="b2:" + "cc" * 32, contributors=contributors,
                        stats=stats, reduction="rda", code_version="fx-det-gate", env_digest="dd" * 16)
    pre = TA._record_preimage(run_id="7e" * 16, run_epoch=0, fragment_id=5, version=17, prev_digest="bb" * 16,
                              digest="aa" * 16, blob_cid="b2:" + "cc" * 32, kind=KIND_UPDATE)
    seed = hashlib.sha256(b"determinism gate TEST key: not a secret").digest()
    return {"canonical_sha256": DV.sha(rec.canonical_bytes()), "record_hash": rec.hash,
            "preimage_sha256": DV.sha(pre), "signature": TA._sign(seed, pre)}


# ---- an expert version --------------------------------------------------------------------------------------

def _shake_normal(counter: list):
    """A stand-in for the tensor library's seeded normal samples (which are NOT the same bytes on arm64 and
    x86_64): the sum of four 16-bit integers of a SHAKE-256 stream, scaled; integer arithmetic and exact
    single precision operations only, so both hosts fold the same evidence."""
    def randn(*size, generator=None, **_kw):
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else tuple(int(x) for x in size)
        n = int(np.prod(shape)) if shape else 1
        counter[0] += 1
        raw = np.frombuffer(hashlib.shake_256(f"determinism expert evidence {counter[0]}".encode()).digest(8 * n), dtype="<u2")
        total = raw.reshape(n, 4).astype(np.int64).sum(axis=1).astype(np.float32)
        vals = (total / np.float32(65536.0) - np.float32(2.0)) * np.float32(1.7320508)
        return torch.from_numpy(vals.reshape(shape) if shape else vals.reshape(())).clone()
    return randn


def expert_version(seed: int = 1, threads: int = 1, shape=None) -> dict:
    """An expert owner's 19 folds under the sealed fixed-order fold arithmetic (lean fold), and the
    independent check told nothing about the folding build."""
    import dataclasses

    import pytest

    import tests.runtime.test_expert_owner_host_check_differential as D
    from mesh.runtime import expert_owner_host_merge as M

    before_threads = torch.get_num_threads()
    real_install, real_randn = M.install, torch.randn
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(M, "install", lambda coord, **kw: real_install(coord, lean=True, arithmetic=1))
        mp.setattr(D, "library_norm_lanes", lambda: 4)      # not read under the sealed arithmetic
        mp.setattr(D, "library_mean_lanes", lambda: 4)
        mp.setattr(torch, "randn", _shake_normal([0]))
        # The learners' evidence as bf16 values (a conversion): the 4-bit evidence codec's ENCODER takes
        # library reductions on the learner, so its bytes differ between library versions, and a vector
        # about the owner's fold must not depend on them. (An evidence artifact is made on a learner and
        # need not be the same bytes on two hosts.)
        real_profile = D.scale_1k_expert_lane_config
        mp.setattr(D, "scale_1k_expert_lane_config", lambda **kw: real_profile(**{**kw, "evidence_codec": "bf16"}))
        out = D.run_case(mp, seed, "stream", shape=shape, threads=threads)
    finally:
        mp.undo()
        torch.randn = real_randn
        torch.set_num_threads(before_threads)
    spec = dataclasses.replace(out["spec"], fold_arithmetic=1, clip_norm_lanes=0, scale_mean_lanes=0, scale_mean_threads=1)
    res = out["fold_by_fold"](spec)
    rep = out["check_again"](spec)
    return {
        "shape": out["shape"], "folds": len(out["kit_checksums"]), "clipped_by_the_kit": int(out["clipped_by_the_kit"]),
        "state_checksums_sha256": DV.sha("\n".join(str(c) for c in out["kit_checksums"]).encode()),
        "scales": [[float(a).hex() for a in sc] for sc in out["kit_scales"]],
        "check_without_build_knowledge_exact": bool(rep.exact) and not (
            res["folds_with_other_masters"] or res["folds_with_other_parameters"] or res["folds_with_other_scales"]),
    }


def make_evidence_fixture(path: Path) -> None:
    """Six evidence artefacts in the 4-bit evidence codec, encoded ONCE (the encoder is the learner's and
    its bytes follow the library): the committed bytes a decode vector is about."""
    import base64

    from mesh.runtime.async_expert_state import ExpertStateKey
    from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence

    frames = []
    for i, width in enumerate((1024, 1024, 4096, 4096, 16384, 16384)):
        vec = (DV.vec(f"evidence fixture {i}", width, 0.6) + np.float32(0.01 * i)).to(torch.bfloat16)
        art = encode_federated_head_evidence(
            vec, run_id="fx-det-gate", membership_epoch=0, key=ExpertStateKey(0, i), composer_id=20_000 + i,
            base_version=i, base_checksum="00" * 32, snapshot_sequence=1, source_step=1, assignment_count=10 + i,
            total_assignment_count=10 + i, codec="hq4", semantics="absolute", adapter_scaling="rslora",
        ).artifact
        frames.append(base64.b64encode(art.to_bytes()).decode())
    path.write_text(json.dumps({"made_on": {"machine": platform.machine(), "torch": torch.__version__}, "frames": frames}) + "\n")


def expert_evidence_decode(fixtures: Path) -> dict:
    """Committed evidence bytes decoded on this host by the kit (what an owner folds) and by the
    independent NumPy decoder (what the check folds): the owner may be x86_64 and the learner arm64."""
    import base64

    from mesh.runtime.expert_fold_oracle import decode_evidence_frame_independent
    from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence

    doc = json.loads((fixtures / "evidence_hq4_frames.json").read_text())
    kit, independent, same = [], [], True
    for b64 in doc["frames"]:
        raw = base64.b64decode(b64)
        row = FederatedHeadEvidence.from_bytes(raw).decode_factor_row(device=torch.device("cpu"))
        row = row[0] if isinstance(row, tuple) else row
        k = row.detach().float().reshape(-1).numpy()
        _man, dec = decode_evidence_frame_independent(raw, prefix_elements=0)
        d = np.asarray(dec, dtype=np.float32).reshape(-1)
        kit.append(DV.sha(k.tobytes()))
        independent.append(DV.sha(d.tobytes()))
        same = same and k.shape == d.shape and bool(np.array_equal(k, d))
    return {"frames": len(kit), "frames_sha256": DV.sha("".join(doc["frames"]).encode()), "kit_decode_sha256": kit,
            "independent_decode_sha256": independent, "kit_equals_independent": same}


# ---- everything ---------------------------------------------------------------------------------------------

def guard_decisions(fixtures: Path) -> dict:
    offers = json.loads(gzip.decompress((fixtures / "offers_guards.json.gz").read_bytes()))
    res = DC.home_run(offers, arithmetic=1, shape=DC.CASES["guards"], loop_extra=DC.VARIANTS["G"])
    if res["problem"] is not None:
        raise SystemExit(f"guards case: {res['problem']}")
    return {**res["summary"], "blob_cids_sha256": DV.sha("\n".join(res["blob_cids"]).encode()),
            "records_sha256": DV.sha("\n".join(res["record_hashes"]).encode())}
    # The checkpoints are left out: the guards' reputation state in the checkpoint's meta carries wall
    # clock times (last_updated_ms, quarantined_until_ms), so a checkpoint is never the same bytes twice.


def trunk_version(fixtures: Path) -> dict:
    offers = json.loads(gzip.decompress((fixtures / "offers_smalldebt.json.gz").read_bytes()))
    run = DV.home_run(offers, arithmetic=1)
    if run["problem"] is not None:
        raise SystemExit(f"trunk case: {run['problem']}")
    return {**run["summary"], "versions_where_stale_cap_binds": run["versions_where_stale_cap_binds"],
            "outer_step_400000": DV.outer_step_case(400_000, arithmetic=1)}


KINDS = ("sum_rule", "trunk_version", "guard_decisions", "router_round", "exact_delta", "compressed_container", "record_proof",
         "expert_version", "expert_evidence_decode")


def compute(kind: str, fixtures: Path):
    if kind == "sum_rule":
        return sum_rule()
    if kind == "trunk_version":
        return trunk_version(fixtures)
    if kind == "guard_decisions":
        return guard_decisions(fixtures)
    if kind == "router_round":
        return router_rounds()
    if kind == "exact_delta":
        return exact_delta_vectors()
    if kind == "compressed_container":
        return container_vectors()
    if kind == "record_proof":
        return record_proof()
    if kind == "expert_evidence_decode":
        return expert_evidence_decode(fixtures)
    if kind == "expert_version":
        return {"small": expert_version(1, torch.get_num_threads()), "large": expert_version(101, torch.get_num_threads(), (512, 512))}
    raise KeyError(kind)


def main(argv) -> int:
    mode, path, fixtures = argv[0], Path(argv[1]), Path(argv[2])
    if mode == "make":
        doc = {k: compute(k, fixtures) for k in KINDS}
        if doc["compressed_container"] is None:
            old = json.loads(path.read_text()) if path.is_file() else {}
            doc["compressed_container"] = old.get("compressed_container")       # made in the environment that has the pinned library
        doc["made_on"] = {"machine": platform.machine(), "torch": torch.__version__, "numpy": np.__version__}
        path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        print("written", path, "container:", "made" if doc["compressed_container"] else "NOT made (no pinned zstd here)")
        return 0
    want = json.loads(path.read_text())
    bad = 0
    for threads in [int(x) for x in argv[3:]] or [torch.get_num_threads()]:
        torch.set_num_threads(threads)
        for k in KINDS:
            got = compute(k, fixtures)
            verdict = "not checked on this host (other zstd library)" if got is None else ("equal" if got == want[k] else "DIFFERENT")
            bad += int(verdict == "DIFFERENT")
            print(json.dumps({"machine": platform.machine(), "torch": torch.__version__, "numpy": np.__version__,
                              "threads": threads, "kind": k, "verdict": verdict}), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
