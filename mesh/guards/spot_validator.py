"""The spot validator: the operator's own trusted machine that replays sampled learner work.

    python -m mesh.guards.spot_validator --spool-root <the homes' reference spool root> \
        --key-file <this validator's Ed25519 key> --backend synthetic|native \
        [--genesis-dir <trunk genesis>] [--seed <run seed>] [--status-out <file>] [--once]

`--spool-root` is the directory the trunk homes were started with (`--reference-spool <root>/<home>`);
this process serves `<root>/<home>/spot/` of every home (and `<root>/spot/`). It is a trusted-side
process like the reference worker: learners never see the directory, the key never leaves this host,
and its public key must be sealed in the run (`update_guards.spot_validator_pubkeys`) or its verdicts
count for nothing.

One request names one committed record: its beacon and its accepted contributions. For each
contribution this process

  1. makes the SAMPLE TAG (its signature over run, beacon and unit) and draws; a unit that is not drawn
     leaves no trace outside this process;
  2. for a drawn unit reads the offer's bytes from the home's offer store (read-only), decodes the fresh
     lanes with the fragment's own class views, RE-EXECUTES the work with the backend, decodes the
     replay the same way and compares (`mesh/guards/spot_stats.py`);
  3. signs a VERDICT: match, mismatch (with every number), or could_not_replay (with the reason).

Backends

``synthetic``  the simulator's learner (`mesh.participant.backends.synthetic.payloads.build_trunk_offer`):
    the exact code path a synthetic learner runs, a pure function of the run seed, the granted block
    window, the base version and the claimed inner steps. Bit-exact on every machine: sealed with
    `spot_exact`.
``native``     a real learner step on this machine's device: delegated to `mesh.guards.spot_replay` when
    that module provides `NativeReplay` (the replay of a real window needs the learner's optimizer state
    and installed versions, which no record carries today: TRUST_SPOT.md says what is and is not
    reproducible). Without it every drawn unit is answered `could_not_replay: backend_not_implemented`,
    which strikes nobody.

Throughput: one replay costs about what the learner's round cost on the same hardware, so the base rate
to seal is (trusted machines) / (fleet size x replay cost ratio): `spot_verdict.rounds_between_checks`.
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

from mesh.guards.spot_stats import PPM, SparseLane, SpotThresholds, compare_lanes, judge
from mesh.guards.spot_verdict import (
    build_verdict, is_sampled, probability_ppm, sample_tag, unit_preimage, verdict_id,
)

REFERENCE_NODE_ID = 4_000_000_002     # names the spot validator inside a replayed lane only
REQUEST_KIND = "spot_units"
SPOT_SUBDIR = "spot"
_ROUTER_CLASS = "router_avg"


class CouldNotReplay(Exception):
    """The unit cannot be replayed (the reason becomes the verdict's); nobody is struck."""


def _decode_fresh(blob: bytes, view: Any, cls: str, *, fragment_id: int, produced: int, node_id: int, cid: str, g_norm: float) -> SparseLane:
    import numpy as np
    import torch

    from mesh.runtime.trunk_syncer.merge import _decode_pair

    fresh, _debt = _decode_pair(bytes(blob), b"", view, cls, int(fragment_id), int(produced), int(node_id), str(cid), "")
    pos = fresh.pos.detach().cpu().numpy() if isinstance(fresh.pos, torch.Tensor) else np.asarray(fresh.pos)
    vals = fresh.vals.detach().cpu().numpy() if isinstance(fresh.vals, torch.Tensor) else np.asarray(fresh.vals)
    vals = vals.astype(np.float32, copy=False)
    if view.is_unit_domain:
        vals = (vals * np.float32(float(g_norm))).astype(np.float32)
    return SparseLane.make(pos.astype(np.int64, copy=False), vals, int(view.numel))


def _decode_debt(blob: bytes, view: Any, cls: str, *, fragment_id: int, produced: int, node_id: int, fresh_blob: bytes, fresh_cid: str,
                 debt_cid: str) -> tuple[SparseLane, float]:
    """(the decoded debt lane: parameter space, never scaled by the lane norm; the density it was encoded at)."""
    import numpy as np
    import torch

    from mesh.runtime.trunk_syncer.merge import _decode_pair

    _fresh, debt = _decode_pair(bytes(fresh_blob), bytes(blob), view, cls, int(fragment_id), int(produced), int(node_id), str(fresh_cid), str(debt_cid))
    pos = debt.pos.detach().cpu().numpy() if isinstance(debt.pos, torch.Tensor) else np.asarray(debt.pos)
    vals = debt.vals.detach().cpu().numpy() if isinstance(debt.vals, torch.Tensor) else np.asarray(debt.vals)
    return SparseLane.make(pos.astype(np.int64, copy=False), vals.astype(np.float32, copy=False), int(view.numel)), float(getattr(debt, "density", 0.0) or 0.0)


class SyntheticReplay:
    """The simulator's learner code, run on the trusted side for one unit."""

    name = "synthetic"
    replays_debt = True

    def __init__(self, *, genesis_dir: str, seed: int) -> None:
        from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis

        self.layouts, _digests, _ = load_layouts_from_genesis(Path(genesis_dir))
        self._genesis_dir = Path(genesis_dir)
        self.seed = int(seed)

    def views(self, fragment_id: int) -> dict[str, Any]:
        from ops.a1 import genesis_manifest as gm
        if getattr(self, "_gm_manifest", None) is None:
            self._gm_manifest = gm.load_manifest(self._genesis_dir)
        return dict(gm.class_views_of(self._gm_manifest, int(fragment_id)))

    def replay(self, unit: Mapping[str, Any], env: Any, body: Mapping[str, Any], *, debt_density: Mapping[str, float] | None = None,
               control: bool = False) -> dict[str, Any]:
        """cls -> (the fresh lane's bytes, its g_norm, its content id) under the node id REFERENCE_NODE_ID;
        with `debt_density` (cls -> the density the learner's debt lane was encoded at) also
        "<cls>.debt" -> (fresh bytes, debt bytes, fresh id, debt id); with `control` the same work on a
        window that was NOT granted (for the paired statistic): the keys then are of that other window."""
        from mesh.guards.grant_citation import window_content_key
        from mesh.participant.backends.synthetic.payloads import build_trunk_offer

        interval = unit.get("interval")
        if not isinstance(interval, Mapping) or len(unit.get("grant_ids") or ()) != 1:
            raise CouldNotReplay("window_not_one_completed_grant")
        lay = self.layouts[int(env.fragment_id)]
        key = window_content_key(interval, int(env.version), steps=int(env.c_steps))
        if control:
            key = f"control-window:{key}"
        density = float(getattr(env, "density", 0.0) or 0.125)
        # the debt lane's density is a sealed ratio of the fresh density; read it off the learner's own
        # frame (the rda class: the avg class has keys that are always dense)
        dd = dict(debt_density or {})
        pick = dd.get("rda") or (min(dd.values()) if dd else 0.0)
        ratios = [round(float(pick) / density, 9)] if pick and density > 0.0 else []
        built = build_trunk_offer(
            seed=self.seed, participant_id="spot-validator", node_id=REFERENCE_NODE_ID, incarnation=1, step=0, layout=lay,
            run_epoch=int(env.run_epoch), term=int(env.term), version=int(env.version), base_digest=str(env.base_digest),
            steps_in_window=max(1, int(env.c_steps)), tokens_in_window=max(1, int(env.c_tokens)),
            density=density, debt_density_ratio=(ratios[0] if len(ratios) == 1 else 0.0), content_key=key,
            **({"objective_bias": float(body["objective_bias"])} if body.get("objective_bias") else {}),
        )
        out: dict[str, Any] = {}
        for ln in built.envelope.lanes:
            fresh = built.packets[(ln.cls, "fresh")]
            out[ln.cls] = (fresh, float(ln.g_norm), str(ln.fresh_cid))
            debt = built.packets.get((ln.cls, "debt"))
            if debt and debt_density and ln.cls in debt_density:
                out[f"{ln.cls}.debt"] = (fresh, debt, str(ln.fresh_cid), str(ln.debt_cid))
        return out


class NotImplementedReplay:
    def __init__(self, name: str) -> None:
        self.name = name

    def replay(self, unit, env, body, **_kw):  # noqa: ANN001
        raise CouldNotReplay("backend_not_implemented")


def make_backend(name: str, *, genesis_dir: str = "", seed: int = 1337, options: Mapping[str, Any] | None = None) -> Any:
    if name == "synthetic":
        return SyntheticReplay(genesis_dir=genesis_dir, seed=seed)
    if name == "native":
        # The replay of a real learner's window from records (mesh/guards/spot_native.py). It needs a source
        # (which run, which relays, which corpus servers: `options`); without one every unit is
        # `could_not_replay: backend_not_implemented`, as before the backend existed.
        if not (options or {}).get("source") and not (options or {}).get("run_object") and not (options or {}).get("work_dir"):
            return NotImplementedReplay(name)
        from mesh.guards.spot_native import NativeReplay
        try:
            return NativeReplay(genesis_dir=genesis_dir, seed=seed, **dict(options or {}))
        except RuntimeError as exc:      # a source that cannot be built judges nothing; it is said, never silent
            print(f"ALARM spot validator: the native backend could not be built: {exc}", file=sys.stderr, flush=True)
            return NotImplementedReplay(name)
    return NotImplementedReplay(name)


class SpotValidator:
    def __init__(self, *, seed_key: bytes, backend: Any, clock_ms: Any = None) -> None:
        from nacl.signing import SigningKey

        self.seed_key = bytes(seed_key)
        self.pubkey_hex = bytes(SigningKey(self.seed_key).verify_key).hex()
        self.backend = backend
        if hasattr(backend, "set_private_key"):
            backend.set_private_key(self.seed_key)      # the continuation's private draws (mesh/guards/spot_stack.py)
        self._deferred: dict[tuple, float] = {}
        self._kept: dict[tuple, dict] = {}
        self.defer_s = float(getattr(backend, "defer_s", 600.0) or 600.0)      # how long a unit waits for its learner's journal or its follower
        self._noted: dict[tuple, None] = {}
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._sealed_now: Mapping[str, Any] = {}
        self._unit_audit: dict | None = None
        self._unit_thresholds: SpotThresholds | None = None
        self.stats: dict[str, Any] = {"requests": 0, "units_considered": 0, "units_drawn": 0, "match": 0, "mismatch": 0,
                                      "could_not_replay": 0, "router_units_skipped": 0, "refused_requests": 0,
                                      "replay_seconds": 0.0, "max_replay_seconds": 0.0, "could_not_replay_reasons": {}}

    # ---- one unit ---------------------------------------------------------------------------------
    def _find_offer(self, offers_dir: str, fragment_id: int, base_version: int, node_id: int, offer_id: str,
                    cids: Mapping[str, Any]) -> Path | None:
        """The stored offer of exactly this base version and exactly these content ids (no search over
        versions: the home says which base version and which bytes it merged)."""
        from mesh.guards.spot_home import offer_file_name

        if not offers_dir:
            return None
        path = Path(offers_dir) / f"f{int(fragment_id)}" / f"v{int(base_version)}" / offer_file_name(node_id, offer_id, cids)
        return path if path.is_file() else None

    def judge_unit(self, body: Mapping[str, Any], unit: Mapping[str, Any], thresholds: SpotThresholds) -> tuple[str, str, dict, list, dict, int, bool]:
        """(result, reason, stats, failed, offer cids, base version, is a router unit)."""
        from mesh.guards.offer_capture import envelope_from_header, read_captured_offer, read_views
        from mesh.guards.spot_home import lane_cids
        from mesh.runtime.trunk_syncer.wire import cid_of

        fid = int(body["fragment_id"])
        want = unit.get("offer_cids")
        if unit.get("base_version") is None or not isinstance(want, Mapping) or not want:
            return "could_not_replay", "home_did_not_say_what_it_merged", {}, [], {}, int(body["record_version"]) - 1, False
        base = int(unit["base_version"])
        want = {str(k): [str(x) for x in v] for k, v in sorted(want.items())}
        cids = {k: v[0] for k, v in want.items()}
        if _ROUTER_CLASS in want:
            return "could_not_replay", "router_fragment", {}, [], cids, base, True
        if str(body.get("offer_source") or "") == "relay":
            # the bytes are the relays' retained packets, fetched by the home for the drawn units only
            from mesh.guards.spot_home import blob_file
            if not isinstance(unit.get("envelope"), Mapping):
                return "could_not_replay", "home_did_not_say_what_it_merged", {}, [], cids, base, False
            env = envelope_from_header({"envelope": dict(unit["envelope"])})
            gone = set(str(c) for c in body.get("blobs_unavailable") or ())
            blobs = {}
            for ln in env.lanes:
                for kind, cid in (("fresh", ln.fresh_cid), ("debt", ln.debt_cid)):
                    if not cid:
                        continue
                    f = blob_file(str(body.get("blobs_dir") or ""), str(cid))
                    if str(cid) in gone or not body.get("blobs_dir") or not f.is_file():
                        return "could_not_replay", "offer_bytes_no_longer_retained_by_the_relays", {}, [], cids, base, False
                    blobs[f"{ln.cls}.{kind}"] = f.read_bytes()
        else:
            path = self._find_offer(str(body.get("offers_dir") or ""), fid, base, int(unit["node_id"]), str(unit["offer_id"]), want)
            if path is None:
                return "could_not_replay", "offer_bytes_unavailable", {}, [], cids, base, False
            header, blobs = read_captured_offer(path)
            env = envelope_from_header(header)
        # The bytes read must be the bytes merged: same node, fragment, offer id, base version, and every
        # blob's content id is the one the home named. Anything else is a fault of the trusted store.
        if (int(env.node_id) != int(unit["node_id"]) or int(env.fragment_id) != fid or str(env.offer_id) != str(unit["offer_id"])
                or int(env.version) != base or lane_cids(env) != want):
            return "could_not_replay", "stored_offer_is_not_the_merged_one", {}, [], cids, base, False
        for ln in env.lanes:
            if cid_of(blobs.get(f"{ln.cls}.fresh", b"")) != str(ln.fresh_cid) or (ln.debt_cid and cid_of(blobs.get(f"{ln.cls}.debt", b"")) != str(ln.debt_cid)):
                return "could_not_replay", "stored_bytes_do_not_have_the_merged_content_ids", {}, [], cids, base, False
        classes = sorted(ln.cls for ln in env.lanes)
        views = read_views(str(body["offers_dir"]), fid) if body.get("offers_dir") else {}
        if not views and hasattr(self.backend, "views"):
            views = self.backend.views(fid)          # the replay's own layout (checked against the signed base digest)
        if any(c not in views for c in classes):
            return "could_not_replay", "class_views_unavailable", {}, [], cids, base, False
        learner: dict[str, SparseLane] = {}
        debt_density: dict[str, float] = {}
        try:
            for ln in env.lanes:
                view = views[ln.cls]
                learner[ln.cls] = _decode_fresh(blobs.get(f"{ln.cls}.fresh", b""), view, ln.cls, fragment_id=fid, produced=base + 1,
                                                node_id=int(env.node_id), cid=str(ln.fresh_cid), g_norm=float(ln.g_norm))
                if ln.debt_cid and blobs.get(f"{ln.cls}.debt"):
                    learner[f"{ln.cls}.debt"], debt_density[ln.cls] = _decode_debt(
                        blobs[f"{ln.cls}.debt"], view, ln.cls, fragment_id=fid, produced=base + 1, node_id=int(env.node_id),
                        fresh_blob=blobs.get(f"{ln.cls}.fresh", b""), fresh_cid=str(ln.fresh_cid), debt_cid=str(ln.debt_cid))
        except Exception as exc:  # noqa: BLE001 - an offer the home accepted decodes; if not, say so, strike nobody
            return "could_not_replay", f"learner_lane_undecodable:{type(exc).__name__}", {}, [], cids, base, False
        # Rule B of spot_audit (the run seals the data span and the audit cadence): what this unit is by its
        # signed marker and the records. A valid marker: judged exactly. A mismatch by rule (an owed audit
        # not performed, a marker not selected, ...): a verdict without a replay. The status goes into the
        # verdict (`audit`), with the marker and the beacon used.
        from mesh.guards.spot_audit import AuditMismatch, thresholds_for as _thresholds_for
        from mesh.guards.spot_stats import STAT_FIELDS
        rule_fail = {"audit": {k: 0 for k in STAT_FIELDS}}
        audit = self.backend.audit_status(unit, env, body) if hasattr(self.backend, "audit_status") else None
        if isinstance(audit, Mapping) and audit.get("status") not in (None, "off"):
            self._unit_audit = dict(audit)
            thresholds = self._unit_thresholds = _thresholds_for(self._sealed_now, str(body.get("run_id", "")), unit.get("grant_ids"), audit)
            if audit["status"] == "unknown":
                return "could_not_replay", str(audit.get("reason") or "audit_status_unknown"), {}, [], cids, base, False
            if audit["status"] == "mismatch":
                return "mismatch", str(audit["reason"]), rule_fail, ["audit:exact"], cids, base, False
        after = getattr(self.backend, "after_verdict", None)
        try:
            replayed = self.backend.replay(unit, env, body, debt_density=debt_density)
            control = self.backend.replay(unit, env, body, control=True) if thresholds.min_paired_cosine_ppm is not None else None
        except CouldNotReplay as exc:
            return "could_not_replay", str(exc), {}, [], cids, base, False
        except AuditMismatch as exc:
            if getattr(self, "_unit_audit", None) is not None:
                self._unit_audit = dict(self._unit_audit, status="mismatch", reason=str(exc))
            if callable(after):
                after(env, "mismatch")
            return "mismatch", str(exc), rule_fail, ["audit:exact"], cids, base, False
        ref_node = int(replayed.pop("__node_id__", REFERENCE_NODE_ID)) if isinstance(replayed, dict) else REFERENCE_NODE_ID
        chained = ref_node != REFERENCE_NODE_ID          # a unit of a continuation: the replay carries the learner's residual
        if {k for k in replayed if not k.endswith(".debt")} != set(classes):
            return "could_not_replay", "replay_has_other_classes", {}, [], cids, base, False

        def ref_lane(src: Mapping[str, Any], cls_name: str) -> SparseLane:
            r_blob, r_norm, r_cid = src[cls_name]
            return _decode_fresh(r_blob, views[cls_name], cls_name, fragment_id=fid, produced=base + 1, node_id=ref_node, cid=r_cid, g_norm=r_norm)

        stats: dict[str, dict[str, int]] = {}
        for cls_name in classes:
            stats[cls_name] = compare_lanes(learner[cls_name], ref_lane(replayed, cls_name),
                                            control=(ref_lane(control, cls_name) if control is not None else None))
            if chained:
                # exact, the carried-over lane too: what the learner sent against what the replay's residual gives
                # (a lane only one side has is compared with an empty one)
                empty = SparseLane.make([], [], int(views[cls_name].numel))
                mine = learner.get(f"{cls_name}.debt", empty)
                got = replayed.get(f"{cls_name}.debt")
                if got is not None:
                    r_fresh, r_debt, r_fcid, r_dcid = got
                    theirs, _d = _decode_debt(r_debt, views[cls_name], cls_name, fragment_id=fid, produced=base + 1, node_id=ref_node,
                                              fresh_blob=r_fresh, fresh_cid=r_fcid, debt_cid=r_dcid)
                else:
                    theirs = empty
                if f"{cls_name}.debt" in learner or got is not None:
                    stats[f"{cls_name}.debt"] = compare_lanes(mine, theirs)
                continue
            if f"{cls_name}.debt" in learner:
                got = replayed.get(f"{cls_name}.debt")
                if got is None and thresholds.exact and getattr(self.backend, "replays_debt_from_reset", False):
                    # An exact unit of a backend that replays from the reset state (an audit window): the
                    # residual is zero there, so the replay has NO debt lane, and a learner's debt lane is
                    # compared with nothing (anything in it is a mismatch).
                    stats[f"{cls_name}.debt"] = compare_lanes(learner[f"{cls_name}.debt"], SparseLane.make([], [], int(views[cls_name].numel)))
                    continue
                if got is None:
                    if getattr(self.backend, "replays_debt", False):
                        return "could_not_replay", "debt_lane_not_replayed", {}, [], cids, base, False
                    continue        # this backend cannot replay the debt lane (it is the learner's carried residual): NOT judged
                if not getattr(self.backend, "replays_debt", False) and not thresholds.exact:
                    continue        # a replay from a zero residual says nothing about a carried residual: NOT judged
                r_fresh, r_debt, r_fcid, r_dcid = got
                ref_debt, _d = _decode_debt(r_debt, views[cls_name], cls_name, fragment_id=fid, produced=base + 1, node_id=REFERENCE_NODE_ID,
                                            fresh_blob=r_fresh, fresh_cid=r_fcid, debt_cid=r_dcid)
                stats[f"{cls_name}.debt"] = compare_lanes(learner[f"{cls_name}.debt"], ref_debt)
        if thresholds.min_probe_gain_ppm is not None and hasattr(self.backend, "loss_probe"):
            try:
                gain = self.backend.loss_probe(unit, env, learner)
            except CouldNotReplay as exc:
                return "could_not_replay", str(exc), {}, [], cids, base, False
            if gain is not None:
                for cls_name in classes:
                    stats[cls_name]["probe_gain_ppm"] = int(gain)
        if hasattr(self.backend, "source") and hasattr(self.backend.source, "note_offer"):
            self.backend.source.note_offer(int(env.node_id), fid, base)      # a signed base version of this learner
        result, failed = judge(stats, thresholds)
        if callable(after):
            after(env, result)
        return result, "", stats, failed, cids, base, False

    def note_request(self, body: Mapping[str, Any]) -> None:
        """Before anything of a request is judged: the signed headers of its units go to the backend (a
        continuation reads the followed learner's journal from every accepted offer, judged here or not)."""
        note = getattr(self.backend, "note_envelope", None)
        if not callable(note):
            return
        from mesh.guards.offer_capture import envelope_from_header
        units = body.get("units") or ()
        if units and not any(isinstance(u.get("envelope"), Mapping) for u in units):
            return
        key = (str(body.get("run_id", "")), int(body.get("fragment_id", -1)), int(body.get("record_version", -1)))
        if key in self._noted:
            return
        self._noted[key] = None
        while len(self._noted) > 50000:
            self._noted.pop(next(iter(self._noted)))
        for unit in units:
            if isinstance(unit.get("envelope"), Mapping):
                try:
                    note(envelope_from_header({"envelope": dict(unit["envelope"])}))
                except Exception:  # noqa: BLE001 - a header that does not parse is said when its unit is judged
                    continue

    # ---- one request ------------------------------------------------------------------------------
    def serve(self, body: Mapping[str, Any], *, only_node: int | None = None, partials: Mapping[int, Any] | None = None) -> dict[str, Any]:
        """One request. Several processes on one spool, each following its own learner (a continuation), share a
        request's units: `only_node`: judge only that learner's units and return them as `{"partial": {offer id:
        verdict}}` (the process that follows it, for the process that answers); `partials`: learner -> what its
        follower handed over (None: not yet: the request waits), used instead of judging those units here."""
        sealed = body.get("sealed") or {}
        if only_node is None:
            self.stats["requests"] += 1
        if self.pubkey_hex not in set(sealed.get("spot_validator_pubkeys") or ()):
            self.stats["refused_requests"] += 1
            return {"ok": False, "error": "this spot validator's key is not sealed in the run"}
        thresholds = SpotThresholds.from_sealed(sealed)
        if not thresholds.is_a_test() and sealed.get("spot_validation") == "enforce":
            self.stats["refused_requests"] += 1
            return {"ok": False, "error": "the request seals no test"}
        run_id, fid, ver = str(body.get("run_id", "")), int(body["fragment_id"]), int(body["record_version"])
        rate = int(sealed.get("spot_sample_rate_ppm", 0))
        verdicts: list[dict[str, Any]] = []
        if only_node is None and str(body.get("offer_source") or "") == "relay" and "blobs_dir" not in body:
            # First pass over a round whose bytes are still on the relays: say which content ids were drawn.
            want: list[str] = []
            for unit in body.get("units") or ():
                pre = unit_preimage(run_id=run_id, beacon=str(body["beacon"]), fragment_id=fid, record_version=ver,
                                    node_id=int(unit["node_id"]), incarnation=int(unit["incarnation"]), offer_id=str(unit["offer_id"]))
                p_ppm = probability_ppm(rate, max(PPM, int(unit.get("weight_ppm", PPM))))
                cids_of = unit.get("offer_cids")
                if is_sampled(sample_tag(self.seed_key, pre), p_ppm) and isinstance(cids_of, Mapping) and _ROUTER_CLASS not in cids_of:
                    want.extend(str(c) for v in cids_of.values() for c in v if c)
            if want:
                self.stats["first_passes"] = self.stats.get("first_passes", 0) + 1
                return {"ok": True, "fragment_id": fid, "record_version": ver, "want": sorted(set(want)), "verdicts": [], "verdict_ids": [],
                        "units": len(body.get("units") or ())}
        self.note_request(body)
        from mesh.guards.spot_chain import Defer
        deferred = 0
        for unit in body.get("units") or ():
            ukey = (fid, ver, int(unit["node_id"]), str(unit["offer_id"]))
            if only_node is not None and int(unit["node_id"]) != int(only_node):
                continue
            if partials is not None and int(unit["node_id"]) in partials:
                got = partials[int(unit["node_id"])]
                if got is None:
                    first = self._deferred.setdefault(("partial",) + ukey, time.time())
                    if time.time() - first <= self.defer_s:
                        deferred += 1
                        continue
                    got = {}                # the follower never answered: its units go unjudged (nobody is struck)
                self._deferred.pop(("partial",) + ukey, None)
                if isinstance(got.get(str(unit["offer_id"])), Mapping):
                    verdicts.append(dict(got[str(unit["offer_id"])]))
                    self.stats["units_from_followers"] = self.stats.get("units_from_followers", 0) + 1
                continue
            if ukey in self._kept:                      # judged in an earlier look at this request (another of its units waited)
                verdicts.append(self._kept[ukey])
                continue
            self.stats["units_considered"] += 1
            pre = unit_preimage(run_id=run_id, beacon=str(body["beacon"]), fragment_id=fid, record_version=ver,
                                node_id=int(unit["node_id"]), incarnation=int(unit["incarnation"]), offer_id=str(unit["offer_id"]))
            tag = sample_tag(self.seed_key, pre)
            p_ppm = probability_ppm(rate, max(PPM, int(unit.get("weight_ppm", PPM))))
            if not is_sampled(tag, p_ppm):
                continue
            t0 = time.perf_counter()
            from mesh.guards.spot_audit import thresholds_for
            unit_thresholds = thresholds_for(sealed, run_id, unit.get("grant_ids"))     # exact on an audit grant
            self._sealed_now, self._unit_audit, self._unit_thresholds = sealed, None, None
            try:
                result, reason, stats, failed, cids, base, router = self.judge_unit(body, dict(unit, sample_tag=tag), unit_thresholds)
                if self._unit_thresholds is not None:
                    unit_thresholds = self._unit_thresholds                               # rule B: exact iff the unit's audit status says so
                self._deferred.pop(ukey, None)
            except Defer:
                # a unit of the followed learner whose journal this process does not hold far enough yet (an earlier
                # offer of the chain is in a request not seen): the request waits; past `defer_s` the unit is not judged
                self.stats["units_considered"] -= 1
                first = self._deferred.setdefault(ukey, time.time())
                if time.time() - first <= self.defer_s:
                    deferred += 1
                    continue
                self.stats["units_considered"] += 1
                self._deferred.pop(ukey, None)
                result, reason, stats, failed, cids, base, router = "could_not_replay", "continuation_not_reached", {}, [], {}, ver - 1, False
            except Exception as exc:  # noqa: BLE001 - a failure of this machine is never a verdict against a learner
                result, reason, stats, failed, cids, base, router = "could_not_replay", f"replay_error:{type(exc).__name__}", {}, [], {}, ver - 1, False
                import traceback
                self.stats["last_replay_error"] = traceback.format_exc()[-1200:]      # this machine's fault: say where
            dt = time.perf_counter() - t0
            if router:
                self.stats["router_units_skipped"] += 1
                continue
            self.stats["units_drawn"] += 1
            self.stats[result] += 1
            self.stats["replay_seconds"] += dt
            self.stats["max_replay_seconds"] = max(self.stats["max_replay_seconds"], dt)
            if result == "could_not_replay":
                r = self.stats["could_not_replay_reasons"]
                r[reason] = r.get(reason, 0) + 1
            verdicts.append(self._kept.setdefault(ukey, build_verdict(
                seed=self.seed_key, run_id=run_id,
                unit=dict(unit, fragment_id=fid, record_version=ver, base_version=base), state_root=str(unit.get("state_root") or ""),
                beacon_kind=str(body["beacon_kind"]), beacon=str(body["beacon"]), tag_hex=tag, p_ppm=p_ppm,
                weight_reasons=list(unit.get("weight_reasons") or ()), backend=str(self.backend.name), result=result, reason=reason,
                stats=stats, thresholds=(unit_thresholds if result != "could_not_replay" else None), failed=failed, offer_cids=cids,
                replay_ms=int(dt * 1000), decided_unix_ms=int(self._clock_ms()), audit=self._unit_audit,
            )))
        if deferred:
            self.stats["requests_deferred"] = self.stats.get("requests_deferred", 0) + 1
            return {"defer": True, "ok": True, "fragment_id": fid, "record_version": ver}
        while len(self._kept) > 20000:
            self._kept.pop(next(iter(self._kept)))
        if only_node is not None:
            return {"ok": True, "partial": {str(v["offer_id"]): v for v in verdicts}}
        for unit in body.get("units") or ():
            self._kept.pop((fid, ver, int(unit["node_id"]), str(unit["offer_id"])), None)
        return {"ok": True, "fragment_id": fid, "record_version": ver, "verdicts": verdicts, "verdict_ids": [verdict_id(v) for v in verdicts],
                "units": len(body.get("units") or ())}


def _spools(root: Path):
    from mesh.guards.reference_queue import ReferenceSpool

    seen = []
    if (root / SPOT_SUBDIR / "req").is_dir():
        seen.append(root / SPOT_SUBDIR)
    if root.is_dir():
        for child in sorted(p for p in root.iterdir() if p.is_dir() and (p / SPOT_SUBDIR / "req").is_dir()):
            seen.append(child / SPOT_SUBDIR)
    for path in seen:
        yield ReferenceSpool(path)


def _claim(spool: Any, rid: str, ttl_s: float) -> Path | None:
    """Take one request for this process (several validator processes may serve one spool: a replay is as
    long as the learner's window, so one process is one learner-window at a time). The claim is a file
    made with O_EXCL beside the request; one older than `ttl_s` is a dead worker's and is taken over."""
    path = spool.root / "req" / f"{rid}.claim"
    for _ in range(2):
        try:
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime <= float(ttl_s):
                    return None
                path.unlink()
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w") as fh:
            fh.write(f"{os.getpid()} {time.time()}\n")
        return path
    return None


ADVERT_BEAT_S = 30.0


def _advert_beat(path: Path, ref: Any, stop: Any) -> None:
    """While the validator lives, its line under `chains/` stays fresh: a pass over the requests that replays a
    continuation's steps takes longer than the others' patience on a loaded host (run c3: the followers'
    verdicts reached no home, the others took their learners for unfollowed)."""
    while not stop.wait(float(ADVERT_BEAT_S)):
        if ref() is None:
            return
        try:
            os.utime(path)
        except OSError:
            pass


def _followed_elsewhere(root: Path, validator: SpotValidator, *, stale_s: float = 300.0) -> set[int]:
    """Several validator processes on one spool: each says which learner it follows (a file under
    `<root>/chains/`, trusted side only), and the others leave the requests that hold that learner's units to
    it. Returns the learners OTHER live processes follow, after writing this process's own line."""
    d = root / "chains"
    mine = d / f"{os.getpid()}.json"
    node = validator.backend.chain_node() if hasattr(validator.backend, "chain_node") else None
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp = mine.with_suffix(".tmp")
        tmp.write_text(json.dumps({"node": (int(node) if node is not None else None), "t": time.time()}))
        os.replace(tmp, mine)
        beat = validator.__dict__.get("_advert_beat")
        if beat is None or beat[0] != mine:
            import threading
            import weakref

            if beat is not None:
                beat[1].set()
            stop = threading.Event()
            validator.__dict__["_advert_beat"] = (mine, stop)
            threading.Thread(target=_advert_beat, args=(mine, weakref.ref(validator), stop), name="spot-advert-beat", daemon=True).start()
        out: set[int] = set()
        validator.__dict__["_free_validators_elsewhere"] = 0
        for f in d.glob("*.json"):
            if f == mine:
                continue
            try:
                if time.time() - f.stat().st_mtime <= stale_s:
                    got = json.loads(f.read_text())["node"]
                    if got is None:
                        # a live process that follows nobody: it can judge the audit windows this one cannot
                        validator.__dict__["_free_validators_elsewhere"] += 1
                        continue
                    other = int(got)
                    if node is not None and other == int(node):
                        # two processes began to follow the same learner: the one with the lower pid keeps it
                        if int(f.stem) < os.getpid():
                            validator.backend.end_chain("another_validator_follows_this_learner")
                            node = None
                            out.add(other)
                        continue
                    out.add(other)
            except (OSError, ValueError, KeyError):
                continue
        return out
    except OSError:
        return set()


def serve_once(root: Path, validator: SpotValidator, *, claim_ttl_s: float = 0.0, limit: int = 0) -> int:
    """Answer the pending requests (`claim_ttl_s` > 0: only those this process can claim; `limit`: at most
    that many per call, so that a worker that shares a spool looks at the newest list again)."""
    done = 0
    spools = list(_spools(root))
    # every pending request's signed headers first (a continuation reads its learner's journal from all of them)
    follows = hasattr(validator, "note_request") and hasattr(getattr(validator, "backend", None), "chain_node")   # a backend with continuations
    if follows:
        noted = validator.__dict__.setdefault("_noted_requests", {})
        for spool in spools:
            for req in spool.pending():
                key = (str(spool.root), str(req.get("id")))
                if str(req.get("kind")) == REQUEST_KIND and key not in noted:
                    noted[key] = None
                    validator.note_request(req.get("body") or {})
            done_dir = spool.root / "done"
            if done_dir.is_dir():
                for path in sorted(done_dir.glob("*.json")):
                    key = (str(spool.root), path.stem)
                    if key in noted:
                        continue
                    try:
                        req = json.loads(path.read_text(encoding="utf-8"))
                    except Exception:  # noqa: BLE001
                        continue
                    noted[key] = None
                    if str(req.get("kind")) == REQUEST_KIND:
                        validator.note_request(req.get("body") or {})
        while len(noted) > 50000:
            noted.pop(next(iter(noted)))
    others = _followed_elsewhere(root, validator) if (claim_ttl_s > 0 and follows) else set()
    prev_mine = validator.backend.chain_node() if (claim_ttl_s > 0 and follows) else None
    for spool in spools:
        for req in spool.pending():
            if str(req.get("kind")) != REQUEST_KIND:
                continue
            rid, body = str(req.get("id")), req.get("body") or {}
            nodes = {int(u.get("node_id", -1)) for u in body.get("units") or ()}
            has_bytes = not (str(body.get("offer_source") or "") == "relay" and "blobs_dir" not in body)
            pdir = spool.root / "partial" / rid
            mine = validator.backend.chain_node() if (claim_ttl_s > 0 and follows) else None
            if mine is not None and mine in nodes and has_bytes and not (pdir / f"{int(mine)}.json").is_file():
                # this process follows one of the request's learners: its verdicts for that learner's units, for
                # whichever process answers the request (it may be this one, below)
                try:
                    part = validator.serve(body, only_node=int(mine))
                except Exception:  # noqa: BLE001
                    part = {"defer": True}
                if part.get("defer"):
                    if claim_ttl_s > 0 and follows:
                        now_mine = validator.backend.chain_node()
                        if now_mine != prev_mine:
                            others = _followed_elsewhere(root, validator)
                            prev_mine = validator.backend.chain_node()
                    continue
                if isinstance(part.get("partial"), dict):
                    pdir.mkdir(parents=True, exist_ok=True)
                    tmp = pdir / f".{int(mine)}.{os.getpid()}.tmp"
                    tmp.write_text(json.dumps(part["partial"], sort_keys=True))
                    os.replace(tmp, pdir / f"{int(mine)}.json")
                if claim_ttl_s > 0 and follows:
                    now_mine = validator.backend.chain_node()
                    if now_mine != prev_mine:
                        others = _followed_elsewhere(root, validator)
                        prev_mine = validator.backend.chain_node()
            partials: dict[int, Any] = {}
            if has_bytes:
                # Pick up ANY partial already written for a learner in this request (even if its follower
                # already ended its continuation — e.g. right after writing a mismatch verdict!), and wait
                # (None) for any learner currently followed elsewhere whose partial is not on disk yet.
                for n in sorted(nodes):
                    f = pdir / f"{int(n)}.json"
                    if f.is_file():
                        try:
                            partials[int(n)] = json.loads(f.read_text())
                            continue
                        except (OSError, ValueError):
                            pass
                    if n in others:
                        partials[int(n)] = None
            if mine is not None and has_bytes and int(validator.__dict__.get("_free_validators_elsewhere", 0)) > 0 and (nodes - {int(mine)}):
                # this process follows a learner and its stack is that learner's: a request that holds other
                # learners' units is answered by a process that follows nobody (it has this one's verdicts above)
                continue
            claim = None
            if claim_ttl_s > 0:
                claim = _claim(spool, rid, claim_ttl_s)
                if claim is None or not (spool.root / "req" / f"{rid}.json").is_file():
                    if claim is not None:      # answered by another worker between the listing and the claim
                        claim.unlink(missing_ok=True)
                    continue
            t0 = time.perf_counter()
            try:
                result = validator.serve(body, partials=partials) if partials else validator.serve(body)
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if claim_ttl_s > 0 and follows:
                now_mine = validator.backend.chain_node()
                if now_mine != prev_mine:
                    others = _followed_elsewhere(root, validator)
                    prev_mine = validator.backend.chain_node()
            if result.get("defer"):
                if claim is not None:
                    claim.unlink(missing_ok=True)    # looked at again at the next pass (by any process): a unit of it waits
                continue
            result = dict(result, kind=REQUEST_KIND, seconds=round(time.perf_counter() - t0, 6))
            spool.answer(rid, result)
            if pdir.is_dir():
                import shutil
                shutil.rmtree(pdir, ignore_errors=True)
            if claim is not None:
                claim.unlink(missing_ok=True)
            done += 1
            if limit and done >= limit:
                return done
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spool-root", required=True)
    ap.add_argument("--key-file", required=True, help="this validator's Ed25519 key (a 32-byte seed file or a node key); see `keygen`")
    ap.add_argument("--backend", default="synthetic", choices=("synthetic", "native"))
    ap.add_argument("--backend-options", default="{}", help="JSON object handed to the native backend, or the path of a file that holds one")
    ap.add_argument("--genesis-dir", default="")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--poll-s", type=float, default=0.25)
    ap.add_argument("--status-out", default="")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--claim-ttl-s", type=float, default=0.0,
                    help="several validator processes serve this spool: take a request only by claiming it (a claim older than this many seconds is a dead worker's); 0: one process, no claims, as before")
    ap.add_argument("--keygen", action="store_true", help="write a new key to --key-file (refuses to overwrite), print its public key, exit")
    args = ap.parse_args(argv)

    from mesh.runtime.backbone.trunk_auth import load_ed25519_keypair, write_ed25519_keypair

    if args.keygen:
        if Path(args.key_file).exists():
            print(f"refused: {args.key_file} exists", file=sys.stderr)
            return 2
        _seed, pub = write_ed25519_keypair(args.key_file)
        print(pub.hex())
        return 0
    seed_key, _pub = load_ed25519_keypair(args.key_file)
    root = Path(args.spool_root)
    root.mkdir(parents=True, exist_ok=True)
    validator = SpotValidator(seed_key=seed_key, backend=make_backend(
        args.backend, genesis_dir=args.genesis_dir, seed=args.seed,
        options=json.loads(Path(args.backend_options).read_text() if args.backend_options.strip()[:1] not in ("{", "") else args.backend_options)))
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    started = time.time()
    last_status = 0.0

    def write_status() -> None:
        doc = {"backend": validator.backend.name, "pid": os.getpid(), "pubkey_hex": validator.pubkey_hex, "started_unix": started,
               "now_unix": time.time(), "stats": validator.stats,
               **({"continuation": validator.backend.chain_status()} if hasattr(validator.backend, "chain_status") else {})}
        tmp = Path(args.status_out).with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, sort_keys=True))
        os.replace(tmp, args.status_out)

    while not stop.is_set():
        n = serve_once(root, validator, claim_ttl_s=float(args.claim_ttl_s), limit=(1 if args.claim_ttl_s > 0 else 0))
        now = time.time()
        if args.status_out and (n or now - last_status > 5.0):
            write_status()
            last_status = now
        if args.once:
            break
        if not n:
            stop.wait(max(0.02, float(args.poll_s)))
    if args.status_out:
        write_status()
    return 0


if __name__ == "__main__":
    # Started as `python -m mesh.guards.spot_validator` this file is the module `__main__`; a backend that
    # imports `mesh.guards.spot_validator` would get a SECOND copy of it, whose `CouldNotReplay` this copy's
    # `except CouldNotReplay` does not catch (found by the first real run of the native backend: every unit
    # was answered `replay_error:CouldNotReplay` instead of its reason). One module, under both names.
    sys.modules.setdefault("mesh.guards.spot_validator", sys.modules[__name__])
    sys.exit(main())
