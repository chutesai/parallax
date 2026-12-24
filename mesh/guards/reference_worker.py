"""The trusted reference learner: answers the trunk homes' requests.

    python -m mesh.guards.reference_worker --spool-root <dir> --backend synthetic \
        --genesis-dir <trunk genesis dir> --seed <run seed> [--status-out <file>] [--once]

`--spool-root` holds one spool per trunk home (`<root>/<home>/req|res|done`, see
`mesh.guards.reference_queue`); a directory that is itself a spool is served too.

Request kinds

``recompute_window`` (layer 4): recompute the update of one granted block window on one base
    version of one fragment and class, with the SAME learner code a learner runs. The result is
    the encoded update lane; the home compares it with what the learners sent.
``loss_probe`` (layer 3): evaluate the held-out objective for a round's merged update and, on a
    regression, for subsets of its contributors (bisection). See `mesh.guards.loss_probe_service`.

Backends

``synthetic``  the simulator's learner (`mesh.participant.backends.synthetic`): no model. Used by
    every test and simulator proof.
``native_cpu``  the real CPU kit learner (`fine3_p2_e8_k2_d128_cpu`, `mesh.guards.spot_stack.RunStack`
    + `PubFollower` + `CorpusBlocks`): constructs the exact run model and trunk partition from the
    run's genesis export (`<work>/export/export_meta.json`), follows published fragment states from the
    relays (digest-checked against committed records), loads verified corpus blocks for the offer's
    granted window (`data_span`, `grant_ids`, or `interval`), runs `SparkBackend.step()` on the home's
    host, and encodes the reference update with `TrunkLearner._build_offer`. Caches replayed windows
    across all fragments and classes so one replay serves every fragment of a window.
``spark`` / ``mlx``  a real GPU learner. NOT IMPLEMENTED here: the command a deployment runs is

        python -m mesh.guards.reference_worker --spool-root <dir shared with the homes> \
            --backend spark --work-dir <run work dir> --corpus-seed-file <reader key>

    and what a GPU home needs beyond ``native_cpu`` (which already solves versioned published-state
    caching via ``PubFollower``, verified granted-block loading via ``CorpusBlocks``, and exact window
    recomputation via ``RunStack``):
      (1) Spark GB10 CUDA: construct ``RunStack`` on ``cuda:0`` for ``fine3_p20_e96_k10_f7168`` with
          ordered reduction kernels (~34.5 s/step -> ~13.8 min per 24-step window, so synchronous
          small-cohort pre-merge screening needs either a short K-step prefix K=1..2 on a dedicated
          GPU alongside an increased ``small_cohort_reference_timeout_ms``, or held-out ``loss_probe``
          + norm screening synchronously with full-window verification asynchronously via
          ``spot_validation``);
      (2) Mac MLX: implement ``RunStack``'s ``reset_to`` / ``train_step`` / ``encode`` over the MLX
          trainer bindings (``mesh.participant.backends.mlx``) with deterministic RNG and versioned
          ``PubFollower`` cache in host RAM.
    Until those GPU backends exist, ``spark`` and ``mlx`` refuse requests with
    ``backend_not_implemented`` and the home leaves the check open (nobody is struck).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping

REFERENCE_NODE_ID = 4_000_000_001  # names the reference machine inside the encoded lane only


class SyntheticBackend:
    """The simulator's learner code, run on the trusted side."""

    name = "synthetic"

    def __init__(self, *, genesis_dir: str, seed: int) -> None:
        from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis

        self.genesis_dir = Path(genesis_dir)
        self.layouts, _digests, _ = load_layouts_from_genesis(self.genesis_dir)
        self.seed = int(seed)
        self.eval_noise = 0.0
        self._views_cache: dict[int, dict[str, Any]] = {}

    def warmup(self) -> None:
        with self._lock:
            self._ensure_ready()

    def _views_for(self, fid: int) -> dict[str, Any]:
        views = self._views_cache.get(int(fid))
        if views is None:
            from ops.a1 import genesis_manifest as gm

            man = gm.load_manifest(self.genesis_dir)
            views = gm.class_views_of(man, int(fid))
            self._views_cache[int(fid)] = views
        return views

    def recompute_window(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], bytes]:
        from mesh.guards.grant_citation import window_content_key
        from mesh.participant.backends.synthetic.payloads import build_trunk_offer

        fid, cls, base_version = int(body["fragment_id"]), str(body["cls"]), int(body["base_version"])
        lay = self.layouts[fid]
        built = build_trunk_offer(
            seed=self.seed, participant_id="reference", node_id=REFERENCE_NODE_ID, incarnation=1, step=0, layout=lay,
            run_epoch=int(body.get("run_epoch", 0)), term=int(body.get("term", 1)), version=base_version,
            base_digest=str(body.get("base_digest", "")), steps_in_window=max(1, int(body.get("c_steps", 1))),
            tokens_in_window=max(1, int(body.get("c_tokens", 1))), density=float(body.get("density") or 0.125),
            debt_density_ratio=0.0, content_key=window_content_key(body["interval"], base_version),
            **({"objective_bias": float(body["objective_bias"])} if body.get("objective_bias") else {}),
        )
        lane = next(ln for ln in built.envelope.lanes if ln.cls == cls)
        return (
            {"ok": True, "node_id": REFERENCE_NODE_ID, "fresh_cid": lane.fresh_cid, "g_norm": float(lane.g_norm), "backend": self.name},
            built.packets[(cls, "fresh")],
        )

    def loss_probe(self, body: Mapping[str, Any], payload: bytes | None) -> dict[str, Any]:
        from mesh.guards.loss_probe_service import synthetic_probe_answer

        return synthetic_probe_answer(body, payload, seed=self.seed, eval_noise=self.eval_noise)

    def screen_small_cohort_offer(self, body: Mapping[str, Any], payload: bytes | None) -> dict[str, Any]:
        """Judge one offer's direction and scale against the reference worker's own update.

        Same-window mode (`interval` provided): recompute the reference update for that granted block
        window and base version, then compute cosine similarity and norm ratio against the offer.
        Loss-probe fallback mode (`interval` absent): evaluate the held-out objective gain of the offer
        and compare its norm against a reference-window update on the reference worker's own data lane.
        """
        import hashlib
        import math
        import numpy as np
        import torch

        from mesh.guards.direction import _sketch_sparse_offer
        from mesh.guards.grant_citation import window_content_key
        from mesh.guards.loss_probe_service import _alignment
        from mesh.participant.backends.synthetic.payloads import build_trunk_offer
        from mesh.runtime.trunk_syncer.merge import CLS_RDA, _decode_pair, f64_dot, f64_norm

        fid = int(body["fragment_id"])
        cls = str(body["cls"])
        base_version = int(body["base_version"])
        lay = self.layouts[fid]
        interval = body.get("interval")
        spot_steps = int(body["spot_steps"]) if body.get("spot_steps") else None
        ckey = window_content_key(interval, base_version, steps=spot_steps) if isinstance(interval, Mapping) else None
        built = build_trunk_offer(
            seed=self.seed, participant_id="reference", node_id=REFERENCE_NODE_ID, incarnation=1, step=0, layout=lay,
            run_epoch=int(body.get("run_epoch", 0)), term=int(body.get("term", 1)), version=base_version,
            base_digest=str(body.get("base_digest", "")), steps_in_window=max(1, int(body.get("c_steps", 1))),
            tokens_in_window=max(1, int(body.get("c_tokens", 1))), density=float(body.get("density") or 0.125),
            debt_density_ratio=0.0, content_key=ckey,
            **({"objective_bias": float(body["objective_bias"])} if body.get("objective_bias") else {}),
        )
        lane = next(ln for ln in built.envelope.lanes if ln.cls == cls)
        view = self._views_for(fid)[cls]
        fresh, _debt = _decode_pair(
            built.packets[(cls, "fresh")], b"", view, cls, fid, base_version + 1,
            REFERENCE_NODE_ID, str(lane.fresh_cid), "",
        )
        pos_np = fresh.pos.detach().cpu().numpy().astype(np.int64, copy=False) if isinstance(fresh.pos, torch.Tensor) else np.asarray(fresh.pos, dtype=np.int64)
        vals = fresh.vals.detach().cpu().numpy().astype(np.float32, copy=False) if isinstance(fresh.vals, torch.Tensor) else np.asarray(fresh.vals, dtype=np.float32)
        if view.is_unit_domain:
            vals = (vals * np.float32(float(lane.g_norm))).astype(np.float32)
        ref_sent = f64_norm(vals) if vals.size else 0.0
        radial_raw = bool(body.get("radial_raw", False))
        ref_norm = float(lane.g_norm) if (cls == CLS_RDA and radial_raw) else float(ref_sent)
        offer_norm = float(body.get("offer_norm", 0.0))
        norm_floor = max(1e-12, float(body.get("norm_floor", 1e-3)))
        norm_ratio = offer_norm / max(ref_norm, norm_floor)

        if ckey is not None and payload:
            offer_sk = np.frombuffer(payload, dtype=np.float32)
            numel = int(body.get("numel", int(view.numel)))
            ref_sk = _sketch_sparse_offer(pos_np, vals, numel=numel, dim=int(offer_sk.size)) if vals.size else np.zeros(offer_sk.size, dtype=np.float32)
            denom = f64_norm(offer_sk) * f64_norm(ref_sk)
            cosine = (f64_dot(offer_sk, ref_sk) / denom) if denom > 0.0 else 0.0
            return {
                "ok": True,
                "mode": "same_window",
                "cosine": float(cosine),
                "ref_norm": float(ref_norm),
                "norm_ratio": float(norm_ratio),
                "backend": self.name,
            }

        # Fallback: held-out loss probe when the reference worker does not train the same span.
        ps = body.get("probe_stat")
        if not isinstance(ps, (list, tuple)) or len(ps) != 3:
            return {"ok": False, "error": "missing probe_stat for loss_probe fallback", "backend": self.name}
        align = _alignment({"sum": float(ps[0]), "sq": float(ps[1]), "nnz": int(ps[2])})
        tag = f"scref:{self.seed}:{fid}:{cls}:{base_version}:{body.get('offer_id', '')}"
        rng = np.random.default_rng(int.from_bytes(hashlib.blake2b(tag.encode(), digest_size=8).digest(), "little"))
        probe_gain = float(align + rng.normal(0.0, float(self.eval_noise)))
        if not math.isfinite(probe_gain):
            probe_gain = 0.0
        return {
            "ok": True,
            "mode": "loss_probe",
            "probe_gain": float(probe_gain),
            "ref_norm": float(ref_norm),
            "norm_ratio": float(norm_ratio),
            "backend": self.name,
        }


class NativeCpuBackend:
    """Real CPU kit learner backend: recomputes the granted window with `RunStack` (`SparkBackend.step()`
    and `TrunkLearner._build_offer`) on the home's host, reading published trunk states via `PubFollower`
    and verified granted tokens via `CorpusBlocks`."""

    name = "native_cpu"

    def __init__(
        self,
        *,
        work_dir: str = "",
        corpus_seed_file: str = "",
        cache_dir: str = "",
        threads: int = 2,
        keep_versions: int = 128,
        max_replay_steps: int = 0,
        max_window_cache: int = 32,
        stack: Any = None,
        follower: Any = None,
        corpus: Any = None,
    ) -> None:
        from collections import OrderedDict

        self.work_dir = str(work_dir)
        self.corpus_seed_file = str(corpus_seed_file)
        self.cache_dir = str(cache_dir)
        self.threads = int(threads)
        self.keep_versions = max(4, int(keep_versions))
        self.max_replay_steps = max(0, int(max_replay_steps))
        self.max_window_cache = max(2, int(max_window_cache))
        self._stack = stack
        self._follower = follower
        self._corpus = corpus
        self._stop_follow: threading.Event | None = None
        self._views_cache: dict[int, dict[str, Any]] = {}
        self._window_cache: "OrderedDict[tuple[Any, ...], dict[str, Any]]" = OrderedDict()
        self._lock = threading.Lock()
        self._ready = bool(stack is not None and follower is not None and corpus is not None)

    def _resolve_corpus_seed(self, work: Path) -> str:
        if self.corpus_seed_file and Path(self.corpus_seed_file).is_file():
            return str(Path(self.corpus_seed_file).resolve())
        for name in ("reference-corpus.seed", "spot-reader.seed", "spot-validator.seed"):
            cand = work / "keys" / name
            if cand.is_file():
                return str(cand)
        raise FileNotFoundError(
            f"no corpus reader seed file under {work / 'keys'} (pass --corpus-seed-file or write keys/reference-corpus.seed)"
        )

    def _ensure_ready(self) -> None:
        if self._ready:
            return
        if not self.work_dir:
            raise RuntimeError("native_cpu backend requires --work-dir")
        import torch
        from mesh.guards.spot_corpus import CorpusBlocks
        from mesh.guards.spot_fleet import apply_trunk_environment, load_run, relay_endpoints
        from mesh.guards.spot_sources import PubFollower, learner_absolute_decoder, relay_reader
        from mesh.guards.spot_stack import fleet_stack_and_source

        if self.threads > 0:
            try:
                torch.set_num_threads(self.threads)
            except Exception:  # noqa: BLE001
                pass

        work = Path(self.work_dir).resolve()
        run_object, info = load_run(work)
        apply_trunk_environment(run_object)
        seed_file = self._resolve_corpus_seed(work)
        corpus = CorpusBlocks.from_work_dir(work, seed_file=seed_file, run_object=run_object)
        stack, _make_source = fleet_stack_and_source(run_object=run_object, info=info, work_dir=str(work))
        cache_dir = self.cache_dir or str(work / "reference_pub_cache")
        follower = PubFollower(
            dict(enumerate(stack.layouts)),
            relay_reader(relay_endpoints(run_object, info), str(run_object["run_id"])),
            cache_dir=cache_dir,
            decode_absolute=learner_absolute_decoder(),
            keep_versions=self.keep_versions,
        )
        try:
            follower.poll_once()
        except Exception:  # noqa: BLE001
            pass
        stop = threading.Event()

        def _follow() -> None:
            while not stop.is_set():
                try:
                    follower.poll_once()
                except Exception:  # noqa: BLE001
                    pass
                stop.wait(1.0)

        threading.Thread(target=_follow, name="ref-worker-pub-follower", daemon=True).start()
        self._stack = stack
        self._follower = follower
        self._corpus = corpus
        self._stop_follow = stop
        self._ready = True

    def warmup(self) -> None:
        with self._lock:
            self._ensure_ready()

    def _views_for(self, fid: int) -> dict[str, Any]:
        views = self._views_cache.get(int(fid))
        if views is None:
            from mesh.runtime.trunk_syncer.merge import class_views

            lay = self._stack.layouts[int(fid)]
            views = dict(class_views(lay))
            self._views_cache[int(fid)] = views
        return views

    def _pubs_at(self, fid: int, base_version: int) -> list[Any]:
        from mesh.guards.spot_native import SourceUnavailable

        genesis = self._stack.genesis_pub()
        n_frags = len(genesis)
        v = int(base_version)
        if v <= 0:
            return genesis
        try:
            target_pub = self._follower.pub(int(fid), v)
        except SourceUnavailable:
            if hasattr(self._follower, "poll_once"):
                try:
                    self._follower.poll_once()
                except Exception:  # noqa: BLE001
                    pass
            target_pub = self._follower.pub(int(fid), v)
        frontier = {}
        if hasattr(self._follower, "frontier"):
            frontier = dict(self._follower.frontier.get((int(fid), v)) or {})
        pubs: list[Any] = []
        for g in range(n_frags):
            if g == int(fid):
                pubs.append(target_pub)
                continue
            vg = int(frontier.get(g, 0))
            if vg > 0:
                try:
                    pubs.append(self._follower.pub(g, vg))
                    continue
                except SourceUnavailable:
                    pass
            pubs.append(genesis[g])
        return pubs

    def _pack_interval_blocks(self, interval: Mapping[str, Any]) -> list[Any]:
        parts = list(self._corpus.manifest.parts(dict(interval)))
        out = []
        for p, item in enumerate(parts):
            unit = {
                "range_id": str(interval.get("range_id", "interval")),
                "part": p,
                "tokens": int(item["tokens"]),
                "member": str(item["member"]),
                "epoch": int(item["epoch"]),
                "rank": int(item["rank"]),
                "block_idx": int(item["block_idx"]),
                "manifest_revision": int(item["manifest_revision"]),
            }
            blk = self._corpus._stream._fetch_and_verify_block(unit)
            out.append(blk.tokens)
        return out

    def _batches_for(self, body: Mapping[str, Any]) -> tuple[list[list[Any]], int, list[float], str]:
        import hashlib
        from mesh.guards import spot_span as SP
        from mesh.guards.spot_stack import rate_of

        stack = self._stack
        accum = max(1, int(stack.accumulation))
        batch_rows = max(1, int(stack.feed.batch_rows))
        seq = int(stack.recipe.seq)
        c_steps = max(1, int(body.get("c_steps", 1) or 1))
        if self.max_replay_steps > 0:
            c_steps = min(c_steps, self.max_replay_steps)
        need_batches = c_steps * accum

        data_span_txt = str(body.get("data_span") or "").strip()
        if data_span_txt:
            span = SP.decode(data_span_txt)
            packed = SP.pack_span(span, self._corpus.blocks_of)
            # Under grant-bound weights, body["c_steps"] is only the steps of one cited grant (e.g. 2),
            # whereas the signed data_span covers the learner's entire training window (e.g. H=24 steps).
            # Always replay the full span (bounded only by max_replay_steps if explicitly set).
            n_steps = len(packed) // accum
            if self.max_replay_steps > 0:
                n_steps = min(n_steps, self.max_replay_steps)
            if n_steps < 1:
                raise ValueError("span_too_short_for_step")
            lrs: list[float] = []
            if span.rates:
                for bits, cnt in span.rates:
                    lrs.extend([rate_of(bits)] * int(cnt))
            if len(lrs) < n_steps:
                lrs.extend([float(stack.max_lr)] * (n_steps - len(lrs)))
            steps_b = [packed[i * accum : (i + 1) * accum] for i in range(n_steps)]
            return steps_b, max(0, int(span.start_step) - 1), lrs[:n_steps], f"span:{span.digest}"

        grant_ids = [str(g) for g in (body.get("grant_ids") or ()) if str(g).strip()]
        interval = body.get("interval") if isinstance(body.get("interval"), Mapping) else None
        raw_blocks_per_grant: list[list[Any]] = []
        win_tag = ""
        if grant_ids:
            win_tag = "gids:" + ",".join(grant_ids)
            for gid in grant_ids:
                raw_blocks_per_grant.append(self._corpus.blocks_of(gid))
        elif interval is not None:
            win_tag = "iv:" + hashlib.sha256(json.dumps(dict(interval), sort_keys=True).encode("utf-8")).hexdigest()[:24]
            raw_blocks_per_grant.append(self._pack_interval_blocks(interval))
        else:
            raise ValueError("no_window_grants_or_span")

        packed_all: list[Any] = []
        for blks in raw_blocks_per_grant:
            if len(packed_all) >= need_batches:
                break
            rem = need_batches - len(packed_all)
            # Pack as many batches as this grant holds (binary-safe fallback if grant has fewer tokens than rem)
            lo, hi = 0, rem
            best: list[Any] = []
            try:
                best = SP.pack_from(blks, (0, 0), rows=batch_rows, seq=seq, batches=rem)
            except SP.SpanError:
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    try:
                        cand = SP.pack_from(blks, (0, 0), rows=batch_rows, seq=seq, batches=mid)
                        best = cand
                        lo = mid
                    except SP.SpanError:
                        hi = mid - 1
            packed_all.extend(best)

        if len(packed_all) < accum:
            raise ValueError("grant_tokens_insufficient_for_one_step")
        # If the cited grant(s) had fewer batches than c_steps*accum, train on all available full steps
        # (and cap at c_steps) so we never fabricate non-granted tokens.
        n_steps = min(c_steps, len(packed_all) // accum)
        steps_b = [packed_all[i * accum : (i + 1) * accum] for i in range(n_steps)]
        lrs = [float(stack.max_lr)] * n_steps
        return steps_b, 0, lrs, f"{win_tag}:n{n_steps}"

    def _recompute_fragment_offer(self, body: Mapping[str, Any]) -> tuple[Any, dict[Any, bytes]]:
        from types import SimpleNamespace

        fid = int(body["fragment_id"])
        base_version = int(body["base_version"])
        steps_b, start_step, lrs, win_tag = self._batches_for(body)
        cache_key = (base_version, win_tag)

        entry = self._window_cache.get(cache_key)
        if entry is not None:
            self._window_cache.move_to_end(cache_key)
        else:
            pubs = self._pubs_at(fid, base_version)
            self._stack.reset_to(pubs)
            for idx, (sb, lr) in enumerate(zip(steps_b, lrs)):
                self._stack.train_step(sb, step=start_step + idx, lr=lr)
            snaps = [self._stack.snapshot_fragment(f) for f in range(len(self._stack.layouts))]
            entry = {
                "pubs": [p.clone() for p in pubs],
                "snaps": snaps,
                "encoded": {},
            }
            self._window_cache[cache_key] = entry
            while len(self._window_cache) > self.max_window_cache:
                self._window_cache.popitem(last=False)

        enc_key = (
            fid,
            int(body.get("c_steps", 1) or 1),
            int(body.get("c_tokens", 1) or 1),
            round(float(body.get("density", 0.0) or 0.0), 6),
            int(body.get("density_epoch", 0) or 0),
        )
        built = entry["encoded"].get(enc_key)
        if built is None:
            ldens = body.get("lane_densities") or {}
            dummy_lanes = [SimpleNamespace(cls=str(c), density=float(d)) for c, d in ldens.items()]
            req_env = SimpleNamespace(
                c_steps=max(1, int(body.get("c_steps", 1) or 1)),
                c_tokens=max(1, int(body.get("c_tokens", 1) or 1)),
                density=float(body.get("density", 0.0) or 0.0),
                density_epoch=max(0, int(body.get("density_epoch", 0) or 0)),
                nominal_tokens_per_step=int(body.get("nominal_tokens_per_step", 0) or 0),
                term=int(body.get("term", 1) or 1),
                lanes=dummy_lanes,
            )
            built = self._stack.encode(
                fid, entry["snaps"][fid], entry["pubs"][fid], base_version, req_env, node_id=REFERENCE_NODE_ID,
            )
            entry["encoded"][enc_key] = built
        return built

    def recompute_window(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], bytes | None]:
        with self._lock:
            self._ensure_ready()
            cls = str(body["cls"])
            r_env, packets = self._recompute_fragment_offer(body)
            lane = next(ln for ln in r_env.lanes if ln.cls == cls)
            return (
                {"ok": True, "g_norm": float(lane.g_norm), "fresh_cid": str(lane.fresh_cid), "backend": self.name},
                packets[(cls, "fresh")],
            )

    def loss_probe(self, body: Mapping[str, Any], payload: bytes | None) -> dict[str, Any]:
        return {"ok": False, "error": "loss_probe_not_implemented_for_native_cpu", "backend": self.name}

    def screen_small_cohort_offer(self, body: Mapping[str, Any], payload: bytes | None) -> dict[str, Any]:
        import numpy as np
        import torch

        from mesh.guards.direction import _sketch_sparse_offer
        from mesh.runtime.trunk_syncer.merge import CLS_RDA, _decode_pair, f64_dot, f64_norm

        if not payload:
            return {"ok": False, "error": "missing_offer_sketch_payload", "backend": self.name}
        with self._lock:
            self._ensure_ready()
            fid = int(body["fragment_id"])
            cls = str(body["cls"])
            base_version = int(body["base_version"])
            r_env, packets = self._recompute_fragment_offer(body)
            lane = next((ln for ln in r_env.lanes if ln.cls == cls), None)
            if lane is None or (cls, "fresh") not in packets:
                return {"ok": False, "error": f"reference_missing_class:{cls}", "backend": self.name}
            view = self._views_for(fid)[cls]
            fresh, _debt = _decode_pair(
                packets[(cls, "fresh")], b"", view, cls, fid, base_version + 1,
                REFERENCE_NODE_ID, str(lane.fresh_cid), "",
            )
            pos_np = fresh.pos.detach().cpu().numpy().astype(np.int64, copy=False) if isinstance(fresh.pos, torch.Tensor) else np.asarray(fresh.pos, dtype=np.int64)
            vals = fresh.vals.detach().cpu().numpy().astype(np.float32, copy=False) if isinstance(fresh.vals, torch.Tensor) else np.asarray(fresh.vals, dtype=np.float32)
            if view.is_unit_domain:
                vals = (vals * np.float32(float(lane.g_norm))).astype(np.float32)
            ref_sent = f64_norm(vals) if vals.size else 0.0
            radial_raw = bool(body.get("radial_raw", False))
            ref_norm = float(lane.g_norm) if (cls == CLS_RDA and radial_raw) else float(ref_sent)
            offer_norm = float(body.get("offer_norm", 0.0))
            norm_floor = max(1e-12, float(body.get("norm_floor", 1e-3)))
            norm_ratio = offer_norm / max(ref_norm, norm_floor)
            offer_sk = np.frombuffer(payload, dtype=np.float32)
            numel = int(body.get("numel", int(view.numel)))
            ref_sk = _sketch_sparse_offer(pos_np, vals, numel=numel, dim=int(offer_sk.size)) if vals.size else np.zeros(offer_sk.size, dtype=np.float32)
            denom = f64_norm(offer_sk) * f64_norm(ref_sk)
            cosine = (f64_dot(offer_sk, ref_sk) / denom) if denom > 0.0 else 0.0
            return {
                "ok": True,
                "mode": "same_window",
                "cosine": float(cosine),
                "ref_norm": float(ref_norm),
                "norm_ratio": float(norm_ratio),
                "backend": self.name,
            }


class NotImplementedBackend:
    def __init__(self, name: str) -> None:
        self.name = name

    def recompute_window(self, body):  # noqa: ANN001
        return {"ok": False, "error": "backend_not_implemented", "backend": self.name}, None

    def loss_probe(self, body, payload):  # noqa: ANN001
        return {"ok": False, "error": "backend_not_implemented", "backend": self.name}

    def screen_small_cohort_offer(self, body, payload):  # noqa: ANN001
        return {"ok": False, "error": "backend_not_implemented", "backend": self.name}


def _spools(root: Path):
    from mesh.guards.reference_queue import ReferenceSpool

    if (root / "req").is_dir():
        yield ReferenceSpool(root)
    for child in sorted(p for p in root.iterdir() if p.is_dir() and (p / "req").is_dir()):
        yield ReferenceSpool(child)


def serve_once(root: Path, backend: Any, stats: dict[str, Any], *, shard_index: int = 0, shard_count: int = 1) -> int:
    done = 0
    for spool in _spools(root):
        for req in spool.pending():
            if shard_count > 1 and _shard_for_request(req, shard_count) != shard_index:
                continue
            _handle_request(spool, req, backend, stats, None)
            done += 1
    return done


def _handle_request(spool: Any, req: Mapping[str, Any], backend: Any, stats: dict[str, Any], stats_lock: threading.Lock | None) -> None:
    kind, rid, body = str(req.get("kind")), str(req.get("id")), req.get("body") or {}
    t0 = time.perf_counter()
    c0 = time.process_time()
    payload = None
    try:
        if kind == "recompute_window":
            result, payload = backend.recompute_window(body)
        elif kind == "loss_probe":
            result = backend.loss_probe(body, spool.request_payload(rid))
        elif kind == "screen_small_cohort_offer":
            result = backend.screen_small_cohort_offer(body, spool.request_payload(rid))
        else:
            result = {"ok": False, "error": f"unknown request kind {kind}"}
    except Exception as exc:  # noqa: BLE001
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    dt = time.perf_counter() - t0
    result = dict(result, kind=kind, seconds=round(dt, 6), cpu_seconds=round(time.process_time() - c0, 6),
                  queue_wait_s=round(max(0.0, time.time() - float(req.get("submitted_unix_ms", 0)) / 1000.0 - dt), 3))
    spool.answer(rid, result, payload=payload)
    if stats_lock is not None:
        stats_lock.acquire()
    try:
        k = stats.setdefault(kind, {"count": 0, "failed": 0, "seconds": 0.0, "cpu_seconds": 0.0, "max_seconds": 0.0, "queue_wait_s": 0.0})
        k["count"] += 1
        k["failed"] += int(not result.get("ok"))
        k["seconds"] += dt
        k["cpu_seconds"] += float(result["cpu_seconds"])
        k["max_seconds"] = max(k["max_seconds"], dt)
        k["queue_wait_s"] += float(result["queue_wait_s"])
    finally:
        if stats_lock is not None:
            stats_lock.release()


def _shard_for_request(req: Mapping[str, Any], n_workers: int) -> int:
    """Route requests sharing the same window (e.g. avg and rda of one offer) to the same worker shard
    so NativeCpuBackend hits its per-worker window cache while distinct offers run in parallel."""
    import hashlib

    body = req.get("body") or {}
    key_str = (
        str(body.get("data_span") or "")
        or ",".join(str(g) for g in (body.get("grant_ids") or ()))
        or str(req.get("id") or "")
    )
    h = hashlib.blake2b(key_str.encode("utf-8", errors="ignore"), digest_size=4).digest()
    return int.from_bytes(h, "big") % max(1, int(n_workers))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spool-root", required=True)
    ap.add_argument("--backend", default="synthetic", choices=("synthetic", "native_cpu", "spark", "mlx"))
    ap.add_argument("--genesis-dir", default="")
    ap.add_argument("--work-dir", default="", help="native_cpu backend: run work directory on the home's host")
    ap.add_argument("--corpus-seed-file", default="", help="native_cpu backend: 32-byte corpus reader seed file")
    ap.add_argument("--cache-dir", default="", help="native_cpu backend: published trunk version cache dir")
    ap.add_argument("--threads", type=int, default=2, help="native_cpu backend: torch CPU thread count")
    ap.add_argument("--workers", type=int, default=1, help="parallel window-sharded OS worker processes (native_cpu)")
    ap.add_argument("--shard-index", type=int, default=0, help="internal: shard index 0..shard_count-1")
    ap.add_argument("--shard-count", type=int, default=1, help="internal: total shard count")
    ap.add_argument("--max-replay-steps", type=int, default=0, help="native_cpu backend: optional cap on steps replayed per window (0 = full c_steps)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--poll-s", type=float, default=0.25)
    ap.add_argument("--synthetic-eval-noise", type=float, default=0.02,
                    help="synthetic backend: standard deviation of the noise of one held-out evaluation, in gain units")
    ap.add_argument("--status-out", default="")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args(argv)

    root = Path(args.spool_root)
    root.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(args.workers))
    shard_index = int(args.shard_index)
    shard_count = max(1, int(args.shard_count))
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    started = time.time()

    # Multi-worker supervisor: spawn N isolated OS worker processes so PyTorch/RunStack state never races across
    # threads, while routing requests sharing the same window (avg/rda) deterministically to the same shard.
    if n_workers > 1 and shard_count == 1:
        import subprocess

        procs: list[subprocess.Popen] = []
        shard_status_paths: list[Path] = []
        status_base = Path(args.status_out) if args.status_out else (root / "reference_worker.status.json")
        for wi in range(n_workers):
            sp = status_base.with_name(f"{status_base.name}.shard{wi}")
            shard_status_paths.append(sp)
            cdir = (
                f"{args.cache_dir}_w{wi}"
                if args.cache_dir
                else (str(Path(args.work_dir) / f"reference_pub_cache_w{wi}") if args.work_dir else "")
            )
            cmd = [
                sys.executable, "-u", "-m", "mesh.guards.reference_worker",
                "--spool-root", str(root),
                "--backend", str(args.backend),
                "--threads", str(args.threads),
                "--workers", "1",
                "--shard-index", str(wi),
                "--shard-count", str(n_workers),
                "--seed", str(args.seed),
                "--poll-s", str(args.poll_s),
                "--status-out", str(sp),
            ]
            if args.work_dir:
                cmd.extend(["--work-dir", str(args.work_dir)])
            if args.corpus_seed_file:
                cmd.extend(["--corpus-seed-file", str(args.corpus_seed_file)])
            if cdir:
                cmd.extend(["--cache-dir", cdir])
            if args.genesis_dir:
                cmd.extend(["--genesis-dir", str(args.genesis_dir)])
            if args.max_replay_steps:
                cmd.extend(["--max-replay-steps", str(args.max_replay_steps)])
            if args.once:
                cmd.append("--once")
            procs.append(subprocess.Popen(cmd))

        def _aggregate_status() -> dict[str, Any]:
            agg: dict[str, dict[str, Any]] = {}
            for sp in shard_status_paths:
                if not sp.is_file():
                    continue
                try:
                    d = json.loads(sp.read_text())
                except Exception:
                    continue
                for kind, st in (d.get("kinds") or {}).items():
                    cur = agg.setdefault(kind, {"count": 0, "failed": 0, "seconds": 0.0, "cpu_seconds": 0.0, "max_seconds": 0.0, "queue_wait_s": 0.0})
                    cur["count"] += int(st.get("count", 0))
                    cur["failed"] += int(st.get("failed", 0))
                    cur["seconds"] += float(st.get("seconds", 0.0))
                    cur["cpu_seconds"] += float(st.get("cpu_seconds", 0.0))
                    cur["max_seconds"] = max(cur["max_seconds"], float(st.get("max_seconds", 0.0)))
                    cur["queue_wait_s"] += float(st.get("queue_wait_s", 0.0))
            return {"backend": str(args.backend), "workers": n_workers, "pid": os.getpid(), "started_unix": started, "now_unix": time.time(), "kinds": agg}

        try:
            while not stop.is_set():
                if args.status_out:
                    doc = _aggregate_status()
                    tmp = Path(args.status_out).with_suffix(".tmp")
                    tmp.write_text(json.dumps(doc, sort_keys=True))
                    os.replace(tmp, args.status_out)
                if args.once and all(p.poll() is not None for p in procs):
                    break
                stop.wait(1.0)
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            for p in procs:
                try:
                    p.wait(timeout=5.0)
                except Exception:
                    p.kill()
            if args.status_out:
                Path(args.status_out).write_text(json.dumps(_aggregate_status(), sort_keys=True))
        return 0

    if args.backend == "synthetic":
        backend: Any = SyntheticBackend(genesis_dir=args.genesis_dir, seed=args.seed)
        backend.eval_noise = float(args.synthetic_eval_noise)
    elif args.backend == "native_cpu":
        backend = NativeCpuBackend(
            work_dir=args.work_dir,
            corpus_seed_file=args.corpus_seed_file,
            cache_dir=args.cache_dir,
            threads=args.threads,
            max_replay_steps=args.max_replay_steps,
        )
        try:
            backend.warmup()
        except Exception:  # noqa: BLE001 - lazy retry on first request if peers not ready yet
            pass
    else:
        backend = NotImplementedBackend(args.backend)
    stats: dict[str, Any] = {}
    last_status = 0.0
    while not stop.is_set():
        n = serve_once(root, backend, stats, shard_index=shard_index, shard_count=shard_count)
        now = time.time()
        if args.status_out and (n or now - last_status > 3.0):
            doc = {"backend": backend.name, "workers": 1, "shard_index": shard_index, "shard_count": shard_count, "pid": os.getpid(), "started_unix": started, "now_unix": now, "kinds": stats}
            tmp = Path(f"{args.status_out}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(doc, sort_keys=True))
            os.replace(tmp, args.status_out)
            last_status = now
        if args.once:
            break
        if not n:
            stop.wait(max(0.02, float(args.poll_s)))
    if args.status_out:
        Path(args.status_out).write_text(json.dumps({"backend": backend.name, "workers": 1, "shard_index": shard_index, "shard_count": shard_count, "pid": os.getpid(), "started_unix": started, "now_unix": time.time(), "kinds": stats}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
