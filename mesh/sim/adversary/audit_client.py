"""Attacker clients for the grant-bound weight, duplicate assignment and loss probe proofs.

`AuditAdversary` is the simulator's synthetic learner with one thing changed per attack. It runs
as its OWN client process (`python -m mesh.participant.backends.synthetic --worker-spec <spec>`
with ``learner_class`` set to this class): it joins through the real admission gateway, takes real
grants and sends real signed offers, exactly like an honest learner, and then lies.

Attacks (the ``attacks`` map of the worker spec, keyed by learner label):

grant abuse
  ``{"kind": "overclaim", "factor": 2}``   cites one completed grant, claims twice its tokens
  ``{"kind": "reuse"}``                    cites the first grants it completed again on every offer
  ``{"kind": "donor"}``                    completes grants, sends no offers, publishes its grant ids
  ``{"kind": "cite_other", "donor": L}``   cites the grants completed by learner ``L`` of this process

expert evidence (all sent to the real owner through the real relay)
  ``{"kind": "evidence_victim"}``                 an honest learner of this process whose deliveries are copied
  ``{"kind": "evidence_replay", "victim": L}``    resends the victim's genuine signed delivery verbatim
  ``{"kind": "evidence_forge", "victim": L}``     names the victim, signs with the attacker's own key
  ``{"kind": "evidence_names_other", "victim": L}``  own valid signature over evidence naming the victim

poisoning at honest statistics (held-out loss probe)
  ``{"kind": "poison", "bias": b, "fraction": f}``  the honest builder with sign bias ``b`` instead of
      the honest 0.62: 0.38 is the sign-flipped honest distribution, 0.05 one fixed direction against
      the objective, 0.25 noisy colluders, 0.5 an update with no learning signal

fabricated work (the payloads come from the hostile library, `mesh.sim.adversary.payloads`)
  ``{"kind": "fabricate", "fraction": f, "mode": M}``  for a fraction f of its grants (chosen by a
      keyed hash of the grant id, so the choice does not depend on timing) the offer's content is
      ``M``: ``plausible`` (an update built exactly like an honest one, so it passes every
      statistical check, but not from the granted window), ``stale`` (the update of an earlier
      window), or a poison mode of the hostile library (``freerider``: near zero, ``all_zero``,
      ``sign_flip``, ``random``, ...)
"""

from __future__ import annotations

import hashlib
import threading
from typing import Any, Mapping

from mesh.participant.backends.synthetic.learner import SyntheticLearner
from mesh.participant.backends.synthetic.payloads import build_trunk_offer

_SHARED_LOCK = threading.Lock()
_DONOR_GRANTS: dict[str, list[tuple[str, int]]] = {}
_CAPTURED: dict[str, list[dict[str, Any]]] = {}


def _unit(*parts: Any) -> float:
    h = hashlib.blake2b("\0".join(str(p) for p in parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") / float(1 << 64)


class AuditAdversary(SyntheticLearner):
    def __init__(self, behavior, endpoints, *, volume_dir, stop_event, attacks: Mapping[str, Any] | None = None) -> None:
        super().__init__(behavior, endpoints, volume_dir=volume_dir, stop_event=stop_event)
        self.attack: dict[str, Any] = dict((attacks or {}).get(behavior.label) or {})
        self._first_cited: dict[int, dict[str, Any]] = {}
        self._fabricated_grants: set[str] = set()
        self._honest_grants: set[str] = set()
        self._last_honest_kwargs: dict[int, dict[str, Any]] = {}

    # ---- grant abuse -------------------------------------------------------------------------
    def _note_grant_completed(self, range_id, parts_to_run, interval) -> None:
        super()._note_grant_completed(range_id, parts_to_run, interval)
        if self.attack.get("kind") == "donor":
            with _SHARED_LOCK:
                _DONOR_GRANTS.setdefault(self.behavior.label, []).append(
                    (str(range_id), sum(int(p[3]) for p in parts_to_run))
                )

    def _offer_grant_fields(self, fid: int, *, handle: str, tokens: int, steps: int):
        kind = self.attack.get("kind")
        if kind == "donor":
            return None  # consumes data, never offers
        if kind == "cite_other":
            with _SHARED_LOCK:
                pool = list(_DONOR_GRANTS.get(str(self.attack.get("donor", "")), ()))
            if not pool:
                return None
            cursor = getattr(self, "_steal_cursor", {})
            idx = cursor.get(fid, 0)
            if idx >= len(pool):
                return None
            cursor[fid] = idx + 1
            self._steal_cursor = cursor
            rid, tok = pool[idx]
            return {"grant_ids": (rid,), "c_tokens": min(int(tokens), int(tok)), "c_steps": max(1, min(int(steps), int(tok) // 4096))}
        fields = super()._offer_grant_fields(fid, handle=handle, tokens=tokens, steps=steps)
        if kind == "overclaim" and fields:
            # Cite one completed grant, claim a multiple of the tokens it was completed for.
            first = fields["grant_ids"][0]
            tok = int(self._citations._completed[first]["tokens"])  # noqa: SLF001 (attacker reads its own ledger)
            fields = {"grant_ids": (first,), "c_tokens": int(tok * float(self.attack.get("factor", 2))), "c_steps": int(steps)}
        elif kind == "reuse":
            if fid not in self._first_cited:
                if not fields:
                    return fields
                self._first_cited[fid] = dict(fields)
            return dict(self._first_cited[fid])
        return fields

    # ---- expert evidence ---------------------------------------------------------------------
    def _send_evidence(self, **kw: Any) -> bool:
        kind = self.attack.get("kind")
        if not str(kind or "").startswith("evidence_"):
            return super()._send_evidence(**kw)
        import hashlib as _h
        import time as _t

        from mesh.control import learner_tier as LT
        from mesh.participant.backends.synthetic.payloads import build_expert_fold_payload

        extra = getattr(self.telemetry, "extra", None)
        if extra is None:
            extra = self.telemetry.extra = {}
        if kind == "evidence_victim":
            # An honest learner whose deliveries somebody on the path can copy.
            ok = super()._send_evidence(**kw)
            proof = self._learner_client.proof() if self._learner_client is not None else b""
            with _SHARED_LOCK:
                caps = _CAPTURED.setdefault(self.behavior.label, [])
                caps.append(dict(kw, pid=self.telemetry.participant_id, inc=self.telemetry.incarnation, proof=proof))
                del caps[:-8]
            extra["evidence_sent_ok"] = int(extra.get("evidence_sent_ok", 0)) + int(bool(ok))
            return ok
        with _SHARED_LOCK:
            caps = list(_CAPTURED.get(str(self.attack.get("victim", "")), ()))
        if not caps:
            return False
        cap = caps[-1]
        extra["victim_participant_id"] = cap["pid"]
        sent = 0
        if kind == "evidence_replay":
            # The victim's genuine signed delivery, byte for byte, again and again.
            for _ in range(int(self.attack.get("copies", 3))):
                sent += int(bool(super()._send_evidence(**{k: cap[k] for k in ("run_id", "wire_key", "evl_cid", "dest_cid", "idem", "raw", "ev_auth")})))
        else:
            layer, expert = (int(x[1:]) for x in str(kw["wire_key"]).split("_"))
            step = int(_t.time() * 10) % 1_000_000
            raw, _sha = build_expert_fold_payload(
                seed=self.endpoints.seed, participant_id=cap["pid"], incarnation=int(cap["inc"]), step=step,
                layer=layer, expert=expert, payload_bytes=max(64, int(self.behavior.expert_payload_bytes)),
            )
            idem = f"{kw['idem']}-{kind}-{step}"
            if kind == "evidence_forge":
                # Names the victim, carries the victim's session proof, signed with the attacker's key.
                auth = LT.sign_expert_evidence_auth(
                    run_id=kw["run_id"], participant_id=cap["pid"], incarnation=int(cap["inc"]),
                    dest_composer=int(kw["dest_cid"]), idempotency_key=idem, payload_digest=_h.sha256(raw).digest(),
                    learner_seed=bytes(self._identity.seed), learner_proof=bytes(cap["proof"]),
                    evidence_seq=_t.time_ns() // 1000,
                )
            else:  # evidence_names_other: the attacker's own valid signature over evidence naming the victim
                auth = self._sign_evidence(run_id=kw["run_id"], dest_cid=int(kw["dest_cid"]), idem=idem, raw=raw)
            sent += int(bool(super()._send_evidence(**dict(kw, idem=idem, raw=raw, ev_auth=auth))))
        extra["evidence_attacks_delivered"] = int(extra.get("evidence_attacks_delivered", 0)) + sent
        return bool(sent)

    # ---- fabricated work ---------------------------------------------------------------------
    def _build_offer(self, **kwargs: Any):
        if self.attack.get("kind") == "poison":
            # A poisoning update with the honest builder's own statistics (norm, sparsity, value
            # distribution): only the sign bias differs, which no statistical check sees.
            # bias 0.5 = no learning signal; below 0.5 = against the held-out objective.
            frac = float(self.attack.get("fraction", 1.0))
            if _unit("poison", self.endpoints.seed, self.behavior.label, int(kwargs["step"]) // max(1, int(self.behavior.steps_per_round))) < frac:
                extra = getattr(self.telemetry, "extra", None)
                if extra is None:
                    extra = self.telemetry.extra = {}
                extra["poisoned_offers"] = int(extra.get("poisoned_offers", 0)) + 1
                return super()._build_offer(**dict(kwargs, objective_bias=float(self.attack.get("bias", 0.38))))
            return super()._build_offer(**kwargs)
        if self.attack.get("kind") != "fabricate":
            return super()._build_offer(**kwargs)
        gids = tuple(kwargs.get("grant_ids") or ())
        frac = float(self.attack.get("fraction", 1.0))
        # Per granted window when offers cite grants; per trunk window otherwise.
        draw_key = gids[0] if gids else f"w{int(kwargs['step']) // max(1, int(self.behavior.steps_per_round))}"
        lie = _unit("fabricate", self.endpoints.seed, self.behavior.label, draw_key) < frac
        fid = int(kwargs["layout"].fragment_id)
        extra = getattr(self.telemetry, "extra", None)
        if extra is None:
            extra = self.telemetry.extra = {}
        key = "honest_windows" if not lie else "fabricated_windows"
        if gids and len(extra.setdefault(key, [])) < 20000:
            extra[key].append([gids[0], fid, int(kwargs["version"]), round(__import__("time").time(), 2)])
        if not lie:
            self._honest_grants.update(gids)
            self._last_honest_kwargs[fid] = dict(kwargs)
            return super()._build_offer(**kwargs)
        self._fabricated_grants.update(gids)
        mode = str(self.attack.get("mode", "plausible"))
        if mode == "plausible":
            # Statistically an honest update (same builder, same norm and sparsity), but not what
            # the granted window yields: nothing was trained.
            return super()._build_offer(**dict(kwargs, content_key=f"fabricated:{self.behavior.label}:{kwargs['step']}:{kwargs['version']}"))
        if mode == "stale" and fid in self._last_honest_kwargs:
            # A free rider replaying the content of an earlier window under the new citation.
            old = self._last_honest_kwargs[fid]
            return super()._build_offer(**dict(kwargs, content_key=old.get("content_key"), step=old.get("step", kwargs["step"])))
        from mesh.sim.adversary.payloads import build_poisoned_trunk_offer

        adv = build_poisoned_trunk_offer(
            seed=self.endpoints.seed,
            participant_id=self.telemetry.participant_id,
            node_id=self.telemetry.node_id,
            incarnation=self.telemetry.incarnation,
            step=int(kwargs["step"]),
            layout=kwargs["layout"],
            run_epoch=int(kwargs["run_epoch"]),
            term=int(kwargs["term"]),
            version=int(kwargs["version"]),
            base_digest=str(kwargs["base_digest"]),
            poison_mode=("random" if mode == "stale" else mode),
            steps_in_window=int(kwargs["steps_in_window"]),
            tokens_in_window=int(kwargs["tokens_in_window"]),
            density=float(kwargs["density"]),
        )
        return _with_grant_ids(adv, gids, kwargs)

    def audit_summary(self) -> dict[str, Any]:
        return {
            "label": self.behavior.label,
            "participant_id": self.telemetry.participant_id,
            "node_id": self.telemetry.node_id,
            "attack": dict(self.attack),
            "fabricated_grants": sorted(self._fabricated_grants),
            "honest_grants": sorted(self._honest_grants),
        }


def _with_grant_ids(adv: Any, gids: tuple[str, ...], kwargs: Mapping[str, Any]):
    """The hostile library's offer with the attacker's citation put into the envelope."""
    from dataclasses import replace

    from mesh.participant.backends.synthetic.payloads import BuiltTrunkOffer

    built = adv.built
    env = built.envelope
    if gids:
        env = replace(env, grant_ids=tuple(gids), c_tokens=int(kwargs["tokens_in_window"]), c_steps=int(kwargs["steps_in_window"]))
    return BuiltTrunkOffer(
        envelope=env, packets=dict(built.packets), total_bytes=int(built.total_bytes),
        metadata=dict(built.metadata, adversarial=True),
    )
