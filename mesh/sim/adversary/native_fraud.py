"""Frauds of a REAL native learner, for the proofs of spot validation (never imported by the honest tree).

    from mesh.sim.adversary.native_fraud import install
    install(adapter, mode, **options)

`adapter` is the `SparkLegacyTrunkAdapter` the trunk binding built (`attach_legacy_trunk_adapter(...)`), with
its `TrunkLearner`; `install` wraps its methods after the binding and its sealed hooks (span, state
commitment, audit windows) are in place, so everything the learner SIGNS is what an honest build signs for
what it CLAIMS: the span of the batches it was served, the citations, the state root, the audit marker.
Only the judgement of the update can tell it apart. An attacker's own copy of the tree calls this from the
binding; nothing in the honest tree does.

Every arithmetic mode prints one line an offer: `ATTACK_ALTERED <mode> <offer id> f<fragment> v<base version>`
when the offer was altered, `ATTACK_HONEST <mode> <offer id> ... <why>` when this build fell back to the honest
offer. `other_data` alters every STEP, so every offer of it is altered and it prints nothing per offer.

Modes:

  fewer_steps_rescaled   fraction=0.25 (of H) or steps=k (the first k steps of every window, counted from
                         the install or the audit reset that opened it; with a sealed `spot_audit_steps: L`
                         pass steps below L, e.g. steps=2). A window of k steps or fewer, or one whose k-th
                         step was not seen, is offered honestly. Offers what those steps produce, rescaled to
                         the norm of the honest window. (This build still computes every step, to know that
                         norm exactly: the strongest version of the cheat for the detector. A real cheat
                         would estimate the norm.)
  debt_poison            scale=1.0, seed=0. An honest fresh lane; the residual the debt lane is offered from
                         has noise added (rms = scale x the rms of the honest window), also on audit windows.
  other_data             Signs the span of the batches it was served and trains every step on other tokens
                         (a fixed permutation of the token ids).
  replay_other           victim=None. Offers another learner's work as its own. With `victim` (another
                         adapter in the same process: tests) the victim's live weights of the fragment at
                         the same base version. Without (a real process holds no other learner's weights and
                         the learner-facing relay reads give records and published blobs, not other learners'
                         offers): the fleet's own last merged step of that fragment, Pub(v) - Pub(v-1),
                         offered again on base v.
  skip_audit             Never performs the reset, never sets the marker (an owed audit is not answered).
  false_marker           Treats every record it installs as selected: honest audit windows, with the reset,
                         on windows that were NOT selected (the claim of selection is the lie).
  unchained              (sealed `spot_continuation`) Honest arithmetic, honest audit windows; every ORDINARY
                         offer is sent without its journal segment (the span's `c`): an offer that is neither
                         anchored nor chained, which no replay can reach.

Option `outside_audit=True` (fewer_steps_rescaled, debt_poison, other_data): THE CHEAT THAT KNOWS ITS AUDIT
WINDOWS. The learner performs its reset itself, so this build is exactly honest on every audit window (every
step of one, every offer of one) and cheats only on the ordinary windows after them. Audit windows alone
never find it; the continuation (mesh/guards/spot_chain.py) does.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any

MODES = ("fewer_steps_rescaled", "debt_poison", "other_data", "replay_other", "skip_audit", "false_marker", "unchained", "sign_flip", "scale_20")


def install(adapter: Any, mode: str, **options: Any) -> dict:
    """Modify the learner; returns a dict of counters the wrappers update."""
    import torch

    if mode not in MODES:
        raise ValueError(f"unknown fraud {mode!r}: one of {MODES}")
    learner = adapter.learner
    audit = getattr(learner, "audit_windows", None)
    stats: dict[str, Any] = {"mode": mode, "offers_altered": 0, "offers_left_honest": 0, "altered_ids": []}
    learner.native_fraud = stats
    outside = bool(options.get("outside_audit"))

    def audit_offer(slot, pend, job, e_live) -> bool:  # noqa: ANN001
        """Whether the honest build would send this offer as an audit offer (the cheat with `outside_audit` leaves it alone)."""
        return bool(outside and audit is not None and audit._decide(slot, pend, job, e_live) is not None)

    def said(what: str, slot: Any, pend: Any, why: str = "") -> None:
        # one line an offer, for the proof's report: which offers this build really altered
        print(f"ATTACK_{what} {mode} {pend.offer_id} f{int(slot.layout.fragment_id)} v{int(pend.version)}" + (f" {why}" if why else ""), flush=True)

    if mode == "skip_audit":
        if audit is not None:
            audit.disabled = True
        return stats
    if mode == "false_marker":
        if audit is not None:
            audit.select_all = True
        return stats
    if mode == "unchained":
        import json
        signed = learner.data_span_fn

        def data_span_fn(fragment_id, job, pend, **kw):  # noqa: ANN001
            fields = signed(fragment_id, job, pend, **kw)
            text = fields.get("data_span") or ""
            if text and '"c":{' in text and '"a":[' not in text:
                doc = json.loads(text)
                doc.pop("c", None)
                fields = dict(fields, data_span=json.dumps(doc, sort_keys=True, separators=(",", ":")))
                stats["offers_altered"] += 1
                stats["altered_ids"].append(str(pend.offer_id))
            return fields

        learner.data_span_fn = data_span_fn
        return stats

    if mode == "other_data":
        bindings = adapter._bindings
        honest_loss = bindings.loss_sum

        def loss_sum(inputs, targets, mask, step):  # noqa: ANN001
            if outside and audit is not None and (audit.window is not None or (audit.journal is not None and audit.journal.broken is not None)):
                return honest_loss(inputs, targets, mask, step)      # inside an audit window (or about to anchor): honest
            stats["offers_altered"] += 1               # (steps, here)
            return honest_loss((inputs * 31 + 7) % 499 + 3, (targets * 31 + 7) % 499 + 3, mask, step)

        object.__setattr__(bindings, "loss_sum", loss_sum)
        return stats

    build = learner._build_offer

    def named_pub(slot, pub):  # noqa: ANN001
        return slot.layout.named(pub)

    def norm_of(snapshot, pub_named):  # noqa: ANN001
        return math.sqrt(sum(float((snapshot[k].float() - pub_named[k].to(snapshot[k].device).float()).square().sum()) for k in snapshot))

    if mode == "sign_flip":
        def _build_offer_flip(slot, pend, job, pub, e_live, **kw):  # noqa: ANN001
            if slot.layout.router:
                return build(slot, pend, job, pub, e_live, **kw)
            pn = named_pub(slot, pub)
            snap = {}
            for key, theta in job.snapshot.items():
                base = pn[key].to(device=theta.device, dtype=torch.float32)
                snap[key] = (base - (theta.float() - base)).to(dtype=theta.dtype)
            stats["offers_altered"] += 1
            stats["altered_ids"].append(str(pend.offer_id))
            said("ALTERED", slot, pend)
            return build(slot, pend, dataclasses.replace(job, snapshot=snap), pub, e_live, **kw)

        learner._build_offer = _build_offer_flip
        return stats

    if mode == "scale_20":
        scale = float(options.get("scale", 20.0))

        def _build_offer_scale(slot, pend, job, pub, e_live, **kw):  # noqa: ANN001
            if slot.layout.router:
                return build(slot, pend, job, pub, e_live, **kw)
            pn = named_pub(slot, pub)
            snap = {}
            for key, theta in job.snapshot.items():
                base = pn[key].to(device=theta.device, dtype=torch.float32)
                snap[key] = (base + scale * (theta.float() - base)).to(dtype=theta.dtype)
            stats["offers_altered"] += 1
            stats["altered_ids"].append(str(pend.offer_id))
            said("ALTERED", slot, pend)
            return build(slot, pend, dataclasses.replace(job, snapshot=snap), pub, e_live, **kw)

        learner._build_offer = _build_offer_scale
        return stats

    if mode == "fewer_steps_rescaled":
        fraction = float(options.get("fraction", 0.25))
        early: dict[int, tuple[int, dict, int]] = {}
        on_step = learner.on_step_completed
        k = int(options["steps"]) if options.get("steps") else max(1, int(math.ceil(fraction * int(learner.cfg.H))))

        def on_step_completed(step, tokens_this_step, step_s=None):  # noqa: ANN001
            # (before the honest boundary handling: the counters are those of the step just made)
            # (the window counters are zeroed by an install and by an audit reset: the k-th step of the window)
            for slot in learner._slots:
                if not slot.layout.router and int(slot.c_steps) + 1 == k:
                    with torch.no_grad():
                        early[int(slot.layout.fragment_id)] = (int(slot.version), learner._snapshot_slot_views(slot), int(step))
            return on_step(step, tokens_this_step, step_s)

        learner.on_step_completed = on_step_completed

        def _build_offer(slot, pend, job, pub, e_live, **kw):  # noqa: ANN001
            if slot.layout.router or audit_offer(slot, pend, job, e_live):
                return build(slot, pend, job, pub, e_live, **kw)
            got = early.get(int(slot.layout.fragment_id))
            # the early snapshot must be of THIS window: taken at its k-th step, on the same base, and the
            # window must be longer than k steps (else the honest offer is what k steps produce)
            if got is None or got[0] != int(pend.version) or got[2] != int(job.step) - int(job.c_steps) + k or int(job.c_steps) <= k:
                stats["offers_left_honest"] += 1
                said("HONEST", slot, pend, "no_early_snapshot_of_this_window")
                return build(slot, pend, job, pub, e_live, **kw)
            pn = named_pub(slot, pub)
            honest, part = norm_of(job.snapshot, pn), norm_of(got[1], pn)
            if not (part > 0.0 and honest > 0.0):
                stats["offers_left_honest"] += 1
                said("HONEST", slot, pend, "zero_window")
                return build(slot, pend, job, pub, e_live, **kw)
            scale = honest / part
            snap = {}
            for key, theta in job.snapshot.items():
                base = pn[key].to(device=theta.device, dtype=torch.float32)
                snap[key] = base.add(got[1][key].to(dtype=torch.float32).sub(base).mul_(scale)).to(dtype=theta.dtype)
            stats["offers_altered"] += 1
            stats["altered_ids"].append(str(pend.offer_id))
            said("ALTERED", slot, pend, f"steps_{k}_of_{int(job.c_steps)}")
            return build(slot, pend, dataclasses.replace(job, snapshot=snap), pub, e_live, **kw)

        learner._build_offer = _build_offer
        return stats

    if mode == "debt_poison":
        scale, seed = float(options.get("scale", 1.0)), int(options.get("seed", 0))
        if audit is not None and not outside:
            audit.residual_check = False

        def _build_offer(slot, pend, job, pub, e_live, **kw):  # noqa: ANN001
            if slot.layout.router or audit_offer(slot, pend, job, e_live):
                return build(slot, pend, job, pub, e_live, **kw)
            pn = named_pub(slot, pub)
            rms = norm_of(job.snapshot, pn) / math.sqrt(max(1, int(slot.layout.numel)))
            gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + int(slot.layout.fragment_id) * 1009 + int(pend.version))
            noise = torch.randn(int(slot.layout.numel), generator=gen, dtype=torch.float32).mul_(scale * max(rms, 1e-8))
            stats["offers_altered"] += 1
            stats["altered_ids"].append(str(pend.offer_id))
            said("ALTERED", slot, pend)
            return build(slot, pend, job, pub, e_live.detach().to(torch.float32).cpu().add(noise).to(e_live.device), **kw)

        learner._build_offer = _build_offer
        return stats

    # replay_other
    victim = options.get("victim")
    previous: dict[int, tuple[int, Any]] = {}
    swap = learner.swap_installs

    def swap_installs(ready, **kw):  # noqa: ANN001
        before = {int(s.layout.fragment_id): (int(s.version), s.pub) for s in learner._slots}
        installed = swap(ready, **kw)
        for item in installed:
            previous[int(item.fragment_id)] = before[int(item.fragment_id)]
        return installed

    learner.swap_installs = swap_installs

    def _build_offer(slot, pend, job, pub, e_live, **kw):  # noqa: ANN001
        fid = int(slot.layout.fragment_id)
        snap = None
        if not slot.layout.router and victim is not None:
            other = victim.learner._slots[fid]
            if int(other.version) == int(pend.version):
                with torch.no_grad():
                    snap = victim.learner._snapshot_slot_views(other)
        elif not slot.layout.router and fid in previous and previous[fid][0] == int(pend.version) - 1:
            pn, old = named_pub(slot, pub), slot.layout.named(previous[fid][1])
            snap = {}
            for key, theta in job.snapshot.items():
                base = pn[key].to(device=theta.device, dtype=torch.float32)
                snap[key] = base.add(base - old[key].to(device=theta.device, dtype=torch.float32)).to(dtype=theta.dtype)
        if slot.layout.router:
            return build(slot, pend, job, pub, e_live, **kw)
        if snap is None:
            stats["offers_left_honest"] += 1
            said("HONEST", slot, pend, "nothing_to_replay_for_this_base")
            return build(slot, pend, job, pub, e_live, **kw)
        stats["offers_altered"] += 1
        stats["altered_ids"].append(str(pend.offer_id))
        said("ALTERED", slot, pend)
        return build(slot, pend, dataclasses.replace(job, snapshot=snap), pub, e_live, **kw)

    learner._build_offer = _build_offer
    return stats


__all__ = ("install", "MODES")
