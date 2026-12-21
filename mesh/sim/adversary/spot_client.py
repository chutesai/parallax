"""Attacker clients for the spot validation proofs: the five cheapest frauds against "do the work".

`SpotFraud` is the simulator's synthetic learner with one thing changed. It runs as its OWN client
process (`python -m mesh.participant.backends.synthetic --worker-spec <spec>` with ``learner_class`` set
to this class): it joins through the real admission gateway, takes real grants, cites them and sends real
signed offers, exactly like an honest learner; only the CONTENT of an offer is not what the granted
work yields. Every fraud keeps the honest builder's statistics (norm, sparsity, value distribution)
unless it says otherwise, so the norm, density and direction screens have nothing to see.

The ``attacks`` map of the worker spec, keyed by learner label, ``{"kind": "spot_fraud", "mode": M,
"fraction": f}``: for a fraction f of its granted windows (chosen by a keyed hash of the grant id, not by
timing) the offer is

``no_training``   an update built like an honest one from nothing (no window, no base): random values at
                  the honest norm and density
``zero``          a near-zero update (the hostile library's free rider)
``other_data``    the honest update of ANOTHER window (the one this learner was granted before): real
                  training, on data it was not granted for this offer
``fewer_steps``   the honest update of the granted window after an eighth of the inner steps it claims
``replay_other``  the values of another learner's honest update (label ``victim`` of this process),
                  re-encoded under the attacker's own identity and citation
``sign_flip``     the honest update with every sign flipped
``scale``         the honest update times ``factor`` (default 3)

``{"kind": "spot_victim"}`` is an honest learner of the same process whose updates `replay_other` copies.
"""
from __future__ import annotations

import dataclasses
import hashlib
import threading
from typing import Any, Mapping

import numpy as np

from mesh.participant.backends.synthetic.learner import SyntheticLearner
from mesh.participant.backends.synthetic.payloads import BuiltTrunkOffer

MODES = ("no_training", "zero", "other_data", "fewer_steps", "replay_other", "sign_flip", "scale")
_LOCK = threading.Lock()
_VICTIM_KEYS: dict[tuple[str, int], str] = {}     # (victim label, fragment) -> its newest honest content key


def _unit(*parts: Any) -> float:
    h = hashlib.blake2b("\0".join(str(p) for p in parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") / float(1 << 64)


def transform_built_offer(built: BuiltTrunkOffer, *, sign: float = 1.0, scale: float = 1.0) -> BuiltTrunkOffer:
    """The same offer with every fresh value multiplied by `sign` (+1 or -1) and its size by `scale`:
    decoded and re-encoded with the real packet codec, content ids and lane norms made to match."""
    from mesh.runtime.backbone import csrda_wire as wire
    from mesh.runtime.trunk_syncer.wire import CLS_RDA, cid_of

    packets = dict(built.packets)
    lanes = []
    for lane in built.envelope.lanes:
        blob = packets.get((lane.cls, "fresh"))
        if blob is None or lane.cls not in ("rda", "avg"):
            lanes.append(lane)
            continue
        contrib = wire.decode_contribution(bytes(blob))
        keys = []
        for key in contrib.keys:
            pkt = key.fresh
            values = (np.asarray(pkt.values) * (-1 if sign < 0 else 1)).astype(np.asarray(pkt.values).dtype)
            scales = np.asarray(pkt.scales, dtype=np.float32)
            if lane.cls != CLS_RDA and scale != 1.0:       # parameter space: the size is in the block scales
                scales = (scales * np.float32(scale)).astype(np.float32)
            keys.append(dataclasses.replace(key, fresh=dataclasses.replace(pkt, values=values, scales=scales)))
        g_norm = float(lane.g_norm) * (float(scale) if lane.cls == CLS_RDA else float(scale))
        summary = np.array(contrib.summary, dtype=np.float32, copy=True)
        summary[0] = np.float32(g_norm)
        raw = wire.encode_contribution_buffered(dataclasses.replace(contrib, keys=keys, summary=summary))
        packets[(lane.cls, "fresh")] = raw
        lanes.append(dataclasses.replace(lane, fresh_cid=cid_of(raw), fresh_bytes=len(raw), g_norm=g_norm, e_norm=float(lane.e_norm) * float(scale)))
    env = dataclasses.replace(built.envelope, lanes=tuple(lanes))
    return BuiltTrunkOffer(envelope=env, packets=packets, total_bytes=sum(len(b) for b in packets.values()),
                           metadata=dict(built.metadata, adversarial=True, lane_cids={ln.cls: {"fresh": ln.fresh_cid, "debt": ln.debt_cid} for ln in lanes}))


class SpotFraud(SyntheticLearner):
    def __init__(self, behavior, endpoints, *, volume_dir, stop_event, attacks: Mapping[str, Any] | None = None) -> None:
        super().__init__(behavior, endpoints, volume_dir=volume_dir, stop_event=stop_event)
        self.attack: dict[str, Any] = dict((attacks or {}).get(behavior.label) or {})
        self._prev_window: dict[int, str] = {}       # fragment -> the window digest of this learner's previous offer there
        self._lied: set[str] = set()
        self._honest: set[str] = set()

    def _note(self, key: str, row: list) -> None:
        extra = getattr(self.telemetry, "extra", None)
        if extra is None:
            extra = self.telemetry.extra = {}
        if len(extra.setdefault(key, [])) < 20000:
            extra[key].append(row)

    def _build_offer(self, **kwargs: Any):
        kind = self.attack.get("kind")
        ckey = str(kwargs.get("content_key") or "")
        fid = int(kwargs["layout"].fragment_id)
        gids = tuple(kwargs.get("grant_ids") or ())
        if kind == "spot_victim":
            if ckey:
                with _LOCK:
                    _VICTIM_KEYS[(self.behavior.label, fid)] = ckey
            return super()._build_offer(**kwargs)
        if kind != "spot_fraud" or not ckey or not gids or kwargs["layout"].is_router_fragment:
            return super()._build_offer(**kwargs)     # no window to lie about: honest
        mode = str(self.attack.get("mode", "no_training"))
        window = ckey.split(":", 1)[0]
        prev = self._prev_window.get(fid)
        self._prev_window[fid] = window
        lie = _unit("spot_fraud", self.endpoints.seed, self.behavior.label, gids[0]) < float(self.attack.get("fraction", 1.0))
        row = [gids[0], fid, int(kwargs["version"]), round(__import__("time").time(), 2)]
        if not lie:
            self._honest.update(gids)
            self._note("honest_windows", row)
            return super()._build_offer(**kwargs)
        ver, steps = int(kwargs["version"]), int(kwargs["steps_in_window"])
        built = None
        if mode == "no_training":
            built = super()._build_offer(**dict(kwargs, content_key=f"nothing:{self.behavior.label}:{kwargs['step']}:{ver}"))
        elif mode == "zero":
            from mesh.sim.adversary.audit_client import _with_grant_ids
            from mesh.sim.adversary.payloads import build_poisoned_trunk_offer

            adv = build_poisoned_trunk_offer(
                seed=self.endpoints.seed, participant_id=self.telemetry.participant_id, node_id=self.telemetry.node_id,
                incarnation=self.telemetry.incarnation, step=int(kwargs["step"]), layout=kwargs["layout"], run_epoch=int(kwargs["run_epoch"]),
                term=int(kwargs["term"]), version=ver, base_digest=str(kwargs["base_digest"]), poison_mode="freerider",
                steps_in_window=steps, tokens_in_window=int(kwargs["tokens_in_window"]), density=float(kwargs["density"]))
            built = _with_grant_ids(adv, gids, kwargs)
        elif mode == "other_data":
            if prev is not None and prev != window:
                built = super()._build_offer(**dict(kwargs, content_key=f"{prev}:v{ver}:s{steps}"))
        elif mode == "fewer_steps":
            if steps >= 2:
                built = super()._build_offer(**dict(kwargs, content_key=f"{window}:v{ver}:s{max(1, steps // 8)}"))
        elif mode == "replay_other":
            with _LOCK:
                victim_key = _VICTIM_KEYS.get((str(self.attack.get("victim", "")), fid))
            if victim_key and victim_key != ckey:
                built = super()._build_offer(**dict(kwargs, content_key=victim_key))
        elif mode == "sign_flip":
            built = transform_built_offer(super()._build_offer(**kwargs), sign=-1.0)
        elif mode == "scale":
            built = transform_built_offer(super()._build_offer(**kwargs), scale=float(self.attack.get("factor", 3.0)))
        if built is None:               # nothing to lie with yet (no earlier window, no victim offer): honest this once
            self._honest.update(gids)
            self._note("honest_windows", row)
            return super()._build_offer(**kwargs)
        self._lied.update(gids)
        self._note("fraud_windows", row)
        return built

    def audit_summary(self) -> dict[str, Any]:
        return {"label": self.behavior.label, "participant_id": self.telemetry.participant_id, "node_id": self.telemetry.node_id,
                "attack": dict(self.attack), "fraud_grants": sorted(self._lied), "honest_grants": sorted(self._honest)}
