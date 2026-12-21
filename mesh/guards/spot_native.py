"""The spot validator's replay of a REAL learner's window, from records alone.

What is replayed. A sampled unit is one accepted trunk contribution of a learner: fragment f, base version
v_f, the grant it cites. The replay runs the learner's own code (`mesh/guards/spot_replay.py`: the native
graph, optimizers and offer builder) for the window's steps on the window's tokens, ALL fragments in one
replay (one forward and backward pass per step serves every fragment), and encodes the fragment's offer the
way the learner does. The other fragments of the same learner and the same window are served from the same
replay (a cache), so the 24 units of one window cost one replay and one control replay.

What it starts from (and how the validator knows it):

  * fragment f: Pub(f, v_f). v_f and the digest of Pub(f, v_f) are fields of the offer the learner SIGNED
    (`Envelope.version`, `base_digest`); the validator's own copy must have that digest or nothing is judged.
  * every other fragment g: Pub(g, v_g) where v_g is the version of g that was the fleet's head when
    Pub(f, v_f) was published (the "frontier" the source recorded when it saw that record), because a
    learner installs every published version as it arrives. Nothing signs which version of g the learner
    held at the first step of f's window: its own offers for g name the base of ITS LAST window of g, which
    is one version older once that round was merged. (The state commitment's `versions` part is where a
    learner will say it; `offer_bases` keeps what its signed offers said, for the report.)
  * the optimizer moments, the adapters and their optimizer, the residual: FRESH (a learner's own are in no
    record). This is why the replay is not bit for bit and the judgement is a tolerance.
  * the expert banks: what the source holds (see the source).

What is judged. Never exactness. Per class of the fragment: the cosine with the replay on the granted
tokens minus the cosine with a replay of the same steps on tokens that were NOT granted (the paired
statistic), the norm ratio, sign agreement; and once per offer the loss probe: the loss on granted tokens
of the published model at the bases, before and after the learner's decoded offer is added to fragment f.

The source. Everything that is not arithmetic comes from a `WindowSource` (below): which shape and recipe,
Pub(fragment, version), the batches of a unit's window, control batches, probe batches. `MemorySource` holds
them in memory (tests, offline analysis of a kept run); `mesh/guards/spot_sources.py` reads a running fleet.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any, Mapping, Sequence

from mesh.guards.spot_stats import PPM, SparseLane

REFERENCE_NODE_ID = 4_000_000_002     # the node id the replay's own offers are encoded under (mesh.guards.spot_validator.REFERENCE_NODE_ID)


class SourceUnavailable(Exception):
    """The source cannot give what a replay needs (the reason becomes the verdict's `could_not_replay`)."""


class MemorySource:
    """A source held in memory.

    recipe            `spot_replay.ReplayRecipe` of the run (shape, H, rows, seq, learning rate, fragments)
    pubs              (fragment, version) -> flat bfloat16 Pub
    windows           window key -> list of batches (x, y, mask) the grant gives, in the learner's order
    control           window key -> batches that were NOT granted to that learner (same count)
    probe             window key -> batches for the loss probe (granted tokens; may be the window's own)
    """

    def __init__(self, recipe: Any, *, pubs: Mapping[tuple[int, int], Any] | None = None, heads: Mapping[int, int] | None = None) -> None:
        self.recipe = recipe
        self.pubs: dict[tuple[int, int], Any] = dict(pubs or {})
        self.heads: dict[int, int] = dict(heads or {})
        self.windows: dict[str, list] = {}
        self.control: dict[str, list] = {}
        self.probe: dict[str, list] = {}
        self.frontier: dict[tuple[int, int], dict[int, int]] = {}  # (fragment, version) -> heads of the others when it was published
        self.offer_bases: dict[tuple[int, int], int] = {}      # (node, fragment) -> base version of its latest offer seen
        self.start_steps: dict[str, int] = {}

    # ---- what a replay asks ------------------------------------------------------------------------
    def window_key(self, unit: Mapping[str, Any]) -> str:
        ids = unit.get("grant_ids") or ()
        if len(ids) != 1:
            raise SourceUnavailable("window_not_one_completed_grant")
        return str(ids[0])

    def pub(self, fragment_id: int, version: int) -> Any:
        got = self.pubs.get((int(fragment_id), int(version)))
        if got is None:
            raise SourceUnavailable(f"published_version_not_held:f{int(fragment_id)}")
        return got

    def base_version(self, unit: Mapping[str, Any], fragment_id: int, at: tuple[int, int] | None = None) -> int:
        """The version of another fragment the learner is taken to have held (module docstring): the head of
        that fragment when the unit's own base (`at` = (fragment, version)) was published."""
        got = (self.frontier.get((int(at[0]), int(at[1]))) or {}).get(int(fragment_id)) if at is not None else None
        if got is None:
            got = self.heads.get(int(fragment_id))
        if got is None:
            raise SourceUnavailable(f"no_version_known:f{int(fragment_id)}")
        return int(got)

    def note_offer(self, node_id: int, fragment_id: int, base_version: int) -> None:
        self.offer_bases[(int(node_id), int(fragment_id))] = int(base_version)

    def _take(self, table: Mapping[str, list], unit: Mapping[str, Any], steps: int, what: str) -> list:
        got = table.get(self.window_key(unit))
        if not got:
            raise SourceUnavailable(f"{what}_unavailable")
        if len(got) < int(steps):
            raise SourceUnavailable(f"{what}_shorter_than_the_window")
        return list(got[:int(steps)])

    def batches(self, unit: Mapping[str, Any], steps: int) -> list:
        return self._take(self.windows, unit, steps, "granted_tokens")

    def control_batches(self, unit: Mapping[str, Any], steps: int) -> list:
        return self._take(self.control, unit, steps, "control_tokens")

    def probe_batches(self, unit: Mapping[str, Any]) -> list:
        return list(self.probe.get(self.window_key(unit)) or self.windows.get(self.window_key(unit)) or ())

    def start_step(self, unit: Mapping[str, Any]) -> int:
        return int(self.start_steps.get(self.window_key(unit), 0))

    def private(self, unit: Mapping[str, Any]) -> Any:
        return None                     # a fresh learner's private state (the stack's genesis)


class NativeReplay:
    """The validator backend `native` (`mesh/guards/spot_validator.py` calls `replay`, `loss_probe`,
    `views`). One stack per process; a replay is a state loaded into it."""

    name = "native"
    replays_debt = False               # a real learner's debt lane is its carried residual: not replayable from records
    replays_debt_from_reset = True     # ... except on an audit window: the residual is zero there, and so is the replay's

    def __init__(self, *, genesis_dir: str = "", seed: int = 0, source: Any = None, stack: Any = None, max_windows: int = 8,
                 **options: Any) -> None:
        if source is None:
            from mesh.guards.spot_sources import source_from_options
            source = source_from_options(genesis_dir=genesis_dir, **options)
        self.source = source
        self._stack = stack if stack is not None else getattr(source, "stack", None)
        # A stack built from the run's own genesis export (mesh/guards/spot_stack.py): audit windows (rule B of
        # spot_audit) are replayed on it, exactly; every other unit keeps the records-only path below, or is
        # answered `not_an_audit_window` with the option `audit_only`.
        self._run = None
        if type(self._stack).__name__ == "RunStack":
            from mesh.guards.spot_stack import RunReplay
            xs = options.get("expert_source")
            if xs is None and options.get("follow_experts"):
                # expert state followed (mesh/guards/spot_experts.py): this process's own store of the published
                # expert versions, read from the relays as they are published
                from mesh.guards.spot_experts import fleet_expert_source
                xs = fleet_expert_source(work_dir=options["work_dir"], stack=self._stack, cache_dir=options.get("expert_cache_dir", ""),
                                         keep=int(options.get("expert_keep", 8)), poll_s=float(options.get("expert_poll_s", 1.0)))
            self._expert_source = xs
            self._run = RunReplay(self._stack, source, max_windows=max_windows, audit_only=bool(options.get("audit_only", False)),
                                  records_only_ppm=options.get("records_only_ppm"),
                                  chain_windows=options.get("chain_windows"), chain_follow_ppm=int(options.get("chain_follow_ppm", 1_000_000)),
                                  expert_source=xs,
                                  chain_grace_s=float(options.get("chain_grace_s", 240.0)), chain_idle_s=float(options.get("chain_idle_s", 1200.0)))
            self._stack = None
        self.audit_only = bool(options.get("audit_only", False))
        self._windows: "OrderedDict[tuple, dict[str, Any]]" = OrderedDict()
        self._max_windows = max(1, int(max_windows))
        self.stats: dict[str, Any] = {"windows_replayed": 0, "window_cache_hits": 0, "replay_seconds": 0.0, "encode_seconds": 0.0,
                                      "probe_seconds": 0.0, "bases_assumed_that_differed": 0}

    # ---- the continuation (mesh/guards/spot_chain.py): the run stack's own ---------------------------
    def set_private_key(self, key: bytes) -> None:
        if self._run is not None:
            self._run.set_private_key(key)

    def note_envelope(self, env: Any) -> None:
        if self._run is not None:
            self._run.note_envelope(env)

    def chain_node(self) -> int | None:
        return self._run.chain_node() if self._run is not None else None

    def end_chain(self, why: str) -> None:
        if self._run is not None:
            self._run._end_chain(str(why))

    def chain_status(self) -> dict[str, Any]:
        r = self._run
        if r is None:
            return {}
        ch = r.chain
        live = None if ch is None else {"node": ch.node, "first_step": ch.A, "limit": ch.limit, "reached": ch.pos, "journal_known_to": ch.logged,
                                        "waiting_segments": len(ch.waiting), **{k: int(v) for k, v in ch.stats.items()}}
        xs = getattr(self, "_expert_source", None)
        return {"stats": {k: v for k, v in r.stats.items()}, "chains_ended": list(r.chains), "chain_live": live,
                "stack": dict(getattr(r.stack, "stats", {})), **({"experts": xs.status()} if xs is not None and hasattr(xs, "status") else {})}

    def after_verdict(self, env: Any, result: str) -> None:
        if self._run is not None:
            self._run.after_verdict(env, result)

    # ---- the stack ---------------------------------------------------------------------------------
    def stack(self) -> Any:
        if self._stack is None:
            from mesh.guards import spot_replay as R
            self._stack = R.NativeCpuStack(self.source.recipe)
        return self._stack

    def views(self, fragment_id: int) -> dict[str, Any]:
        from mesh.runtime.trunk_syncer.merge import class_views
        if self._run is not None:
            return self._run.views(fragment_id)
        return class_views(self.stack().layouts[int(fragment_id)])

    def audit_status(self, unit: Mapping[str, Any], env: Any, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Rule B of spot_audit for this unit (needs the run stack: without one the rule is not judged)."""
        if self._run is None:
            return {"status": "off", "reason": ""}
        return self._run.audit_status(unit, env, body)

    # ---- one window, all fragments ------------------------------------------------------------------
    def _window(self, unit: Mapping[str, Any], env: Any, control: bool) -> dict[str, Any]:
        from mesh.guards import spot_replay as R
        from mesh.guards.spot_validator import CouldNotReplay

        src = self.source
        try:
            key = (int(unit["node_id"]), src.window_key(unit), bool(control))
            fid = int(env.fragment_id)
            hit = self._windows.get(key)
            if hit is not None:
                if hit["bases"][fid] != int(env.version):
                    # the replay assumed another base for this fragment than the one its offer names: the
                    # fragment's delta is then taken against the base that WAS trained from (counted)
                    self.stats["bases_assumed_that_differed"] += 1
                self.stats["window_cache_hits"] += 1
                self._windows.move_to_end(key)
                return hit
            stack = self.stack()
            n = len(stack.layouts)
            if not (0 <= fid < n):
                raise CouldNotReplay("fragment_outside_the_replayed_shape")
            bases = [int(env.version) if f == fid else src.base_version(unit, f, (fid, int(env.version))) for f in range(n)]
            pub = [src.pub(f, bases[f]) for f in range(n)]
            if str(stack.layouts[fid].digest(pub[fid])) != str(env.base_digest):
                raise CouldNotReplay("published_version_differs_from_the_offers_signed_base_digest")
            steps = max(1, int(getattr(env, "c_steps", 0) or stack.recipe.H))
            steps = min(steps, 4 * int(stack.recipe.H))
            batches = src.control_batches(unit, steps) if control else src.batches(unit, steps)
            t0 = time.perf_counter()
            theta, state = R.run_window(stack, R.WindowState(pub=pub, private=src.private(unit)), batches, steps,
                                        start_step=src.start_step(unit))
            self.stats["replay_seconds"] += time.perf_counter() - t0
            self.stats["windows_replayed"] += 1
        except SourceUnavailable as exc:
            raise CouldNotReplay(str(exc)) from None
        got = {"bases": bases, "pub": pub, "theta": theta, "steps": steps, "offers": {}, "losses": list(getattr(state, "losses", ()))}
        self._windows[key] = got
        while len(self._windows) > self._max_windows:
            self._windows.popitem(last=False)
        return got

    def replay(self, unit: Mapping[str, Any], env: Any, body: Mapping[str, Any], *, debt_density: Any = None, control: bool = False) -> dict[str, Any]:
        """cls -> (the replay's fresh lane bytes, its g_norm, its content id), encoded under REFERENCE_NODE_ID
        at the offer's own version number (the decoder is keyed by it)."""
        from mesh.guards import spot_replay as R
        from mesh.guards.spot_validator import CouldNotReplay

        if self._run is not None:
            # the run stack replays audit windows; nothing else is replayed on a run stack today (the
            # records-only replay below runs on the measurement harness's own construction)
            return self._run.replay(unit, env, body, debt_density=debt_density, control=control)
        if self.audit_only:
            raise CouldNotReplay("not_an_audit_window")
        win = self._window(unit, env, control)
        fid = int(env.fragment_id)
        off = win["offers"].get((fid, int(env.version)))
        if off is None:
            t0 = time.perf_counter()
            try:
                off = R.encode_window(self.stack(), fid, win["theta"][fid], win["pub"][fid], None, int(env.version), steps=win["steps"],
                                      tokens=int(getattr(env, "c_tokens", 0) or 0) or None, node_id=REFERENCE_NODE_ID)
            except ValueError as exc:
                raise CouldNotReplay(f"replay_not_finite:{exc}") from None
            self.stats["encode_seconds"] += time.perf_counter() - t0
            win["offers"][(fid, int(env.version))] = off
        out: dict[str, Any] = {}
        for ln in off.envelope.lanes:
            out[ln.cls] = (off.packets[(ln.cls, "fresh")], float(ln.g_norm), str(ln.fresh_cid))
            debt = off.packets.get((ln.cls, "debt"))
            if debt and ln.debt_cid and debt_density and ln.cls in debt_density:
                # the replay's own debt lane (from a zero residual): only an exact unit is compared with it
                out[f"{ln.cls}.debt"] = (off.packets[(ln.cls, "fresh")], debt, str(ln.fresh_cid), str(ln.debt_cid))
        return out

    # ---- the loss probe ------------------------------------------------------------------------------
    def loss_probe(self, unit: Mapping[str, Any], env: Any, lanes: Mapping[str, SparseLane]) -> int | None:
        """(loss before - loss after) / loss before, in ppm, on the probe batches: before = the published
        model at the window's bases, after = the same with the learner's decoded offer (fresh lanes and debt
        lanes as decoded) added to fragment f. None: no probe batches. Uses the window already replayed."""
        import numpy as np
        import torch

        from mesh.guards.spot_validator import CouldNotReplay

        if self._run is not None:
            return None
        try:
            batches = self.source.probe_batches(unit)
        except SourceUnavailable:
            batches = []
        if not batches or self._run is not None:
            return None
        win = self._window(unit, env, False)
        fid = int(env.fragment_id)
        stack = self.stack()
        t0 = time.perf_counter()
        before = win.get("probe_before")
        if before is None:
            before = win["probe_before"] = float(stack.eval_loss(win["pub"], batches, self.source.private(unit)))
        dense = np.zeros(int(stack.layouts[fid].numel), dtype=np.float32)
        for lane in lanes.values():
            if int(lane.numel) != dense.size:
                raise CouldNotReplay("learner_lane_is_not_of_this_fragment")
            np.add.at(dense, lane.pos, lane.vals)
        moved = list(win["pub"])
        moved[fid] = win["pub"][fid].to(torch.float32) + torch.from_numpy(dense)
        after = float(stack.eval_loss(moved, batches, self.source.private(unit)))
        self.stats["probe_seconds"] += time.perf_counter() - t0
        if not (before > 0.0 and np.isfinite(before)):
            return None
        if not np.isfinite(after):
            return -PPM
        return int(max(-PPM, min(PPM, round((before - after) / before * PPM))))


def window_report(replay: NativeReplay) -> dict[str, Any]:
    return dict(replay.stats, windows_held=len(replay._windows))


__all__: Sequence[str] = ("MemorySource", "NativeReplay", "SourceUnavailable", "REFERENCE_NODE_ID", "window_report")
